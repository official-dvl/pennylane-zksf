"""A PennyLane device backed by the ZKSF simulation service.

The point of running here rather than locally is reach and evidence: engines
that go past the ~30-qubit statevector wall, and a statement of accuracy with
approximate results. `device.error_info()` returns what the service reported for
the last execution, because a number with no statement of its accuracy is the
thing this service exists to replace.

Deliberately not differentiable. Each execution is a billed cloud job, so
parameter-shift differentiation through it would be slow and expensive, and
PennyLane would issue those shifted tapes without the user seeing the cost.
`supports_derivatives()` returns False and PennyLane falls back to computing
gradients over whole executions, which is honest about what it costs.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pennylane as qml
from pennylane.devices import Device, ExecutionConfig
from pennylane.devices.preprocess import validate_device_wires
from pennylane.measurements import (
    CountsMP,
    ExpectationMP,
    ProbabilityMP,
    SampleMP,
)
from pennylane.tape import QuantumScript
from pennylane.transforms import broadcast_expand
from pennylane.wires import Wires

from pennylane_zksf._client import ServiceClient

__all__ = ["ZKSFDevice"]

#: engine name -> the qubit ceiling the service enforces. Mirrored here so an
#: oversized circuit is refused before it is billed, not after a round trip.
ENGINE_LIMITS = {
    None: None,                 # router decides
    "exact.cpu": 29,
    "exact.gpu": 32,
    "exact.tpu": 29,            # Google TPU, one machine per request
    "clifford": 5000,
    "mps.quimb.cpu": 128,
    "mps.aer.cpu": 63,          # Aer's own ceiling for this method
    "pauli.cpu": 200,
    "noisy.cpu": 29,
    # Real gate hardware. These were absent, and because the constructor
    # validates against this table, naming one raised "unknown engine": a
    # PennyLane user had no route to a QPU at all, which is the opposite of
    # the point. Ceilings are braket_qpu.DEVICES max_qubits.
    "qpu.rigetti": 108,         # Rigetti Cepheus-1-108Q, superconducting
    "qpu.ionq": 36,             # IonQ Forte Enterprise 1, trapped ion
    "qpu.iqm.emerald": 54,      # IQM Emerald, superconducting
    "qpu.iqm.garnet": 20,       # IQM Garnet, superconducting
    "qpu.aqt.ibex": 12,         # AQT IBEX Q1, trapped ion
}

#: The subset of ENGINE_LIMITS that is real hardware rather than simulation.
#: Kept as its own name so callers can ask the question without string-matching
#: on "qpu.", and so a future engine that breaks that prefix convention does
#: not silently fall out of the set.
HARDWARE_ENGINES = frozenset(
    {"qpu.rigetti", "qpu.ionq", "qpu.iqm.emerald", "qpu.iqm.garnet", "qpu.aqt.ibex"}
)

#: Seconds to wait for a result when `timeout` is not given.
DEFAULT_TIMEOUT = 600.0
#: A TPU job creates its own machine and deletes it afterwards: about four minutes
#: when one is free at once, and the search for one can take seven more. The job
#: runs, and is billed, whether or not anyone is still waiting for it.
TIMEOUTS = {"exact.tpu": 1800.0}


class ZKSFDevice(Device):
    """PennyLane device that executes on the ZKSF service.

        import pennylane as qml
        dev = qml.device("zksf.simulator", wires=4, shots=1024, token=TOKEN)

    A batch of tapes goes in one request. PennyLane already hands `execute` a
    sequence whenever it broadcasts or differentiates, so the sweep endpoint is
    the natural fit rather than an extra feature: N tapes become one job.
    """

    name = "zksf.simulator"

    def __init__(
        self,
        wires=None,
        shots=1024,
        *,
        engine: str | None = None,
        token: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        **engine_params: Any,
    ):
        # Shots are kept here rather than handed to Device: PennyLane 0.40+
        # deprecated device-level shots in favour of the tape's own, and passing
        # them up emits a warning on every construction. A tape that names its
        # shots wins; this is only the fallback when it does not.
        super().__init__(wires=wires)
        self._default_shots = int(shots) if shots else 1024
        if engine is not None and engine not in ENGINE_LIMITS:
            raise ValueError(
                f"unknown engine {engine!r}; choose from "
                f"{sorted(k for k in ENGINE_LIMITS if k)} or leave it unset to let "
                f"the router pick the cheapest that fits"
            )
        self._engine = engine
        self._params = engine_params
        if timeout is None:
            timeout = TIMEOUTS.get(engine, DEFAULT_TIMEOUT)
        self._client = ServiceClient(base_url=base_url, token=token, timeout=timeout)
        self._last_error_info: list[dict | None] = []

    # ----------------------------------------------------------- capabilities

    def supports_derivatives(self, execution_config=None, circuit=None) -> bool:
        """False, and deliberately. See the module docstring."""
        return False

    def preprocess_transforms(self, execution_config: ExecutionConfig | None = None):
        """Turn a broadcast parameter into one circuit per value.

        That is what makes a sweep reach `execute` as a batch. Without it the
        values go into the program as one array, which no OpenQASM parser takes."""
        program = super().preprocess_transforms(execution_config)
        program.add_transform(broadcast_expand)
        return program

    def error_info(self) -> list[dict | None]:
        """What the service reported on the accuracy of each tape of the last
        execution: a convergence check, a measured bound or, from an exact
        engine, that only shot noise remains.

        None for a tape whose job gave no answer. This is the reason to use this
        device over a local simulator, so it is a first-class accessor rather
        than something buried in a result object."""
        return list(self._last_error_info)

    # -------------------------------------------------------------- execution

    def execute(
        self,
        circuits: QuantumScript | Sequence[QuantumScript],
        execution_config: ExecutionConfig | None = None,
    ):
        single = isinstance(circuits, QuantumScript)
        tapes: list[QuantumScript] = [circuits] if single else list(circuits)
        for tape in tapes:
            self._check(tape)
        engine = self._engine_for(tapes)
        tapes = [self._with_measured_wires(t) for t in tapes]
        programs = self._program_wires(tapes)
        for tape, wires in zip(tapes, programs):
            self._check_size(tape, wires)

        shots = self._shots_for(tapes)
        qasms = [self._to_qasm(t, wires) for t, wires in zip(tapes, programs)]
        observable = self._observable_for(tapes, programs)

        if len(qasms) == 1:
            job = self._client.run_one(
                qasms[0], shots=shots, engine=engine,
                observable=observable, params=self._params,
            )
            items = [{"status": "done", "result": job["result"]}]
        else:
            job = self._client.run_batch(
                qasms, shots=shots, engine=engine,
                observable=observable, params=self._params,
            )
            items = job["results"]

        self._last_error_info = [
            ((it.get("result") or {}).get("error_info") if it["status"] == "done" else None)
            for it in items
        ]

        results = [
            self._to_pennylane(tape, wires, item)
            for tape, wires, item in zip(tapes, programs, items)
        ]
        return results[0] if single else tuple(results)

    # ---------------------------------------------------------------- helpers

    def _check(self, tape: QuantumScript) -> None:
        for mp in tape.measurements:
            if not isinstance(mp, (CountsMP, SampleMP, ProbabilityMP, ExpectationMP)):
                raise NotImplementedError(
                    f"{type(mp).__name__} is not supported by this device. It "
                    f"returns measurement counts, so qml.counts, qml.sample, "
                    f"qml.probs and qml.expval of a Pauli observable work; "
                    f"state-vector and variance measurements do not."
                )
        if len(tape.measurements) != 1:
            raise NotImplementedError(
                f"this device returns one measurement per circuit, got "
                f"{len(tape.measurements)}. Split them into separate circuits; "
                f"they will still travel in a single batched request."
            )
        if tape.measurements[0].mv is not None:
            raise NotImplementedError(
                "this device returns the outcomes of the final measurement, not of "
                "a qml.measure in the middle of the circuit"
            )
        if tape.shots.has_partitioned_shots:
            raise NotImplementedError(
                "this device takes one shot count per run, not a sequence of them. "
                "Run the circuit once for each."
            )

    def _check_size(self, tape: QuantumScript, wires: Wires) -> None:
        limit = ENGINE_LIMITS.get(self._engine)
        n = len(wires)
        if limit is not None and n > limit:
            raise ValueError(
                f"engine {self._engine!r} runs up to {limit} qubits, this circuit "
                f"needs {n}. Pick a larger engine or leave engine unset to let the "
                f"router choose."
            )
        mp = tape.measurements[0]
        if isinstance(mp, ProbabilityMP):
            # A list of 2**n numbers. Finding out that it does not fit in memory
            # after the run would mean paying for an answer nobody can read.
            try:
                np.empty(2 ** len(mp.wires))
            except (MemoryError, OverflowError, ValueError) as exc:
                raise ValueError(
                    f"qml.probs over {len(mp.wires)} wires is a list of "
                    f"2**{len(mp.wires)} numbers, more than fits in memory here. Name "
                    f"fewer wires, or use qml.counts."
                ) from exc

    # ------------------------------------------------------------------ wires

    def _wire_order(self, wires: Wires) -> Wires:
        """`wires` in the order PennyLane reads them: the device's own order, or,
        for a device made without wires, number order when they are 0 to n-1 and
        the order of first use when they are anything else."""
        if self.wires:
            return Wires([w for w in self.wires if w in wires])
        if set(wires) == set(range(len(wires))):
            return Wires(range(len(wires)))
        return Wires(wires)

    def _with_measured_wires(self, tape: QuantumScript) -> QuantumScript:
        """The tape with its measurement naming its wires.

        `qml.counts()` names none and means all of the device's. A wire the device
        does not have raises WireError, as it does on PennyLane's own devices."""
        (tape,), _ = validate_device_wires(
            tape, self.wires or self._wire_order(tape.wires), name=self.name
        )
        return tape

    def _program_wires(self, tapes: list[QuantumScript]) -> list[Wires]:
        """The wires each program carries: qubit i of the program is the i-th.

        A simulator is sent the wires a gate touches. Any other wire is still in
        its starting state, so it reads 0 for certain, and a wider state would
        cost more to say the same. Hardware is sent every wire that is measured:
        a 0 from a real machine has to be measured, not assumed.
        """
        found = []
        for tape in tapes:
            mp = tape.measurements[0]
            touched = [op.wires for op in tape.operations]
            touched += [Wires(getattr(op, "work_wires", None) or []) for op in tape.operations]
            if mp.obs is not None or self._engine in HARDWARE_ENGINES:
                touched.append(mp.wires)
            found.append(Wires.all_wires(touched) or mp.wires[:1])
        if any(isinstance(t.measurements[0], ExpectationMP) for t in tapes):
            # One observable goes with the whole batch, so its letters have to
            # mean the same qubits in every program.
            found = [Wires.all_wires(found)] * len(tapes)
        return [self._wire_order(wires) for wires in found]

    @staticmethod
    def _to_qasm(tape: QuantumScript, wires: Wires) -> str:
        """The tape as OpenQASM 2, with qubit i being the i-th of `wires`.

        PennyLane can add the gates that turn an observable's basis into the
        measured one. `qml.counts(qml.PauliX(0))` needs them. An expectation value
        does not: the service is given the observable itself, and rotating first
        would answer a different question with a plausible number.

        A `gphase` line is a phase of the whole circuit. No measurement can see it
        and OpenQASM 2 has no statement for it, so it is left out."""
        rotate = not isinstance(tape.measurements[0], ExpectationMP)
        text = qml.to_openqasm(tape, wires=wires, rotations=rotate)
        if callable(text):
            # PennyLane 0.42 takes only a QNode there and hands back a function;
            # the tape writes itself.
            text = tape.to_openqasm(wires=wires, rotations=rotate)
        return "".join(
            line for line in text.splitlines(keepends=True) if not line.startswith("gphase(")
        )

    #: Engines that return an expectation value. The statevector and stabilizer
    #: engines return counts only, so an expval tape sent to them comes back
    #: with expectation=None. Verified against the service, not assumed.
    EXPECTATION_ENGINES = {"pauli.cpu"}

    def _engine_for(self, tapes: list[QuantumScript]) -> str | None:
        """Route an expectation tape to an engine that computes one.

        `qml.expval` is how most PennyLane code is written, and the router's
        default choice returns counts rather than an expectation, so leaving
        this alone would make the common case fail. Only applied when no engine
        was pinned: a pinned engine is a decision, and overriding it silently
        would be worse than the error."""
        if not any(isinstance(t.measurements[0], ExpectationMP) for t in tapes):
            return self._engine
        if self._engine is None:
            return "pauli.cpu"
        if self._engine not in self.EXPECTATION_ENGINES:
            raise ValueError(
                f"engine {self._engine!r} returns measurement counts, not expectation "
                f"values, so qml.expval has nothing to read. Use "
                f"{sorted(self.EXPECTATION_ENGINES)} for expectation values, or leave "
                f"engine unset and one will be chosen."
            )
        return self._engine

    def _shots_for(self, tapes: list[QuantumScript]) -> int:
        """One shot count per request, so tapes in a batch must agree."""
        wanted = {t.shots.total_shots for t in tapes if t.shots.total_shots}
        if len(wanted) > 1:
            raise ValueError(
                f"a batch shares one shot count, got {sorted(wanted)}. Execute the "
                f"differing circuits separately."
            )
        return int(wanted.pop()) if wanted else self._default_shots

    def _observable_for(
        self, tapes: list[QuantumScript], programs: list[Wires]
    ) -> list | None:
        """Expectation tapes carry an observable; the service needs it in
        [coefficient, pauli_string] form. All tapes in a batch share one."""
        obs = [t.measurements[0].obs for t in tapes if isinstance(t.measurements[0], ExpectationMP)]
        if not obs:
            return None
        if len(obs) != len(tapes):
            raise NotImplementedError(
                "a batch mixes expectation values with sampled measurements; "
                "execute them separately"
            )
        terms = [self._pauli_terms(o, wires) for o, wires in zip(obs, programs)]
        first = terms[0]
        if any(t != first for t in terms):
            raise NotImplementedError(
                "a batch shares one observable, but these tapes ask for different "
                "ones. Execute them separately; the parameter sweep case, where "
                "the observable is fixed and the circuit varies, is the supported one."
            )
        return first

    @staticmethod
    def _pauli_terms(obs, wires) -> list:
        """PennyLane observable -> [[coeff, "IIZZ"], ...].

        The service reads Pauli strings in Qiskit order, rightmost character is
        qubit 0, which is the first of `wires`, so the string is built in reverse."""
        try:
            sentence = qml.pauli.pauli_sentence(obs)
        except Exception as exc:
            raise NotImplementedError(
                f"observable {obs} could not be written as a sum of Pauli words, "
                f"which is the form the service accepts"
            ) from exc
        position = {wire: i for i, wire in enumerate(wires)}
        out = []
        for word, coeff in sentence.items():
            chars = ["I"] * len(position)
            for wire, letter in word.items():
                chars[position[wire]] = letter
            out.append([float(np.real(coeff)), "".join(reversed(chars))])
        return out

    def _to_pennylane(self, tape: QuantumScript, wires: Wires, item: dict):
        """Map one service result onto what the tape asked for.

        `wires` are the wires the program carried, first one first."""
        if item["status"] != "done":
            raise RuntimeError(
                f"evaluation {item.get('index')} returned no result "
                f"({item.get('reason') or item.get('error')})"
            )
        result = item["result"] or {}
        mp = tape.measurements[0]

        if isinstance(mp, ExpectationMP):
            value = result.get("expectation")
            if value is None:
                # Never substitute a number here. An expectation of 0.0 is a
                # perfectly plausible answer, so a fabricated one is
                # indistinguishable from a real result and would be trusted.
                raise RuntimeError(
                    f"the run returned no expectation value (engine "
                    f"{result.get('error_info', {}).get('method') or self._engine!r}). "
                    f"Expectation values come from "
                    f"{sorted(self.EXPECTATION_ENGINES)}."
                )
            return float(value)

        # The service writes an outcome the way Qiskit does, first qubit on the
        # RIGHT. PennyLane writes the first wire on the LEFT, and everything it
        # does with an outcome relies on that, so the string is turned round here,
        # once. A register for mid-circuit measurements stands to the left of ours.
        idle = Wires([w for w in mp.wires if w not in wires])
        counts: dict[str, int] = {}
        for outcome, times in sorted((result.get("counts") or {}).items()):
            bits = outcome.replace(" ", "")[-len(wires):][::-1]
            if len(bits) != len(wires):
                raise RuntimeError(
                    f"the run returned an outcome of {len(bits)} bits for {len(wires)} wires"
                )
            bits += "0" * len(idle)
            counts[bits] = counts.get(bits, 0) + int(times)
        if not counts:
            raise RuntimeError("the run returned no counts")

        # From here PennyLane's own code: it picks out the wires that were asked
        # for, in the order they were asked for, and turns outcomes into
        # eigenvalues when an observable was named.
        order = Wires.all_wires([wires, idle])
        if isinstance(mp, SampleMP):
            # Individual shots, in a fixed order so a run is reproducible from
            # its counts.
            rows = np.array([[int(b) for b in bits] for bits in counts])
            rows = np.repeat(rows, list(counts.values()), axis=0)
            # One sampled wire is a flat list in PennyLane 0.42 and a column after
            # it. The measurement declares which.
            shape = mp.shape(shots=len(rows), num_device_wires=len(mp.wires))
            return mp.process_samples(rows, order).reshape(shape)
        return mp.process_counts(counts, order)
