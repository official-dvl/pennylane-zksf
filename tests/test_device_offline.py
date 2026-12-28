"""Device tests against a stub service: no token, no network, no account.

These are the tests the public repository runs in CI. The full suite in the
private repository drives the real API, which catches contract drift; these
catch everything that is the device's own responsibility — conversion, wire
order, routing, refusals and how a failed evaluation is reported.
"""
from __future__ import annotations

import re
import warnings

import httpx
import numpy as np
import pennylane as qml
import pytest
from pennylane.tape import QuantumScript
from pennylane.wires import WireError

from pennylane_zksf import ConnectionLost, ZKSFDevice
from pennylane_zksf.device import ENGINE_LIMITS, HARDWARE_ENGINES


class StubService:
    """Stands in for the HTTP client. Records what the device asked for, so a
    test can assert on the request rather than only on the answer."""

    def __init__(self, counts=None, expectation=None, fail_indices=()):
        self.counts = counts if counts is not None else {"00": 30, "11": 34}
        self.expectation = expectation
        self.fail_indices = set(fail_indices)
        self.calls: list[dict] = []

    def _result(self):
        return {
            "counts": self.counts,
            "expectation": self.expectation,
            "error_info": {"method": "stub", "truncation_error": 0.0},
            "resources": {},
        }

    def run_one(self, qasm2, shots, engine, observable, params):
        self.calls.append(
            {"kind": "one", "n": 1, "shots": shots, "engine": engine,
             "observable": observable, "qasm": qasm2}
        )
        return {"status": "done", "result": self._result()}

    def run_batch(self, qasms, shots, engine, observable, params):
        self.calls.append(
            {"kind": "batch", "n": len(qasms), "shots": shots, "engine": engine,
             "observable": observable, "qasm": qasms}
        )
        return {
            "status": "done",
            "summary": {"total": len(qasms)},
            "results": [
                {"index": i, "status": "error", "result": None,
                 "error": "MemoryError: bond dimension exceeded available memory"}
                if i in self.fail_indices
                else {"index": i, "status": "done", "result": self._result()}
                for i in range(len(qasms))
            ],
        }


class BasisService(StubService):
    """Runs circuits of X, CNOT, SWAP and Toffoli gates and answers the way the
    service does: the first qubit is the character on the RIGHT.

    Such a circuit has one possible outcome, so the device can be held to
    PennyLane's own simulator exactly rather than within some tolerance."""

    @staticmethod
    def outcome(qasm2: str) -> str:
        bits = [0] * int(re.search(r"qreg q\[(\d+)\]", qasm2).group(1))
        for line in qasm2.splitlines():
            name = re.match(r"[A-Za-z]*", line).group()
            q = [int(i) for i in re.findall(r"q\[(\d+)\]", line)]
            if name == "x":
                bits[q[0]] ^= 1
            elif name == "rx":
                half_turns = float(re.search(r"\((.*?)\)", line).group(1)) / np.pi
                assert half_turns == round(half_turns), f"not one outcome: {line}"
                bits[q[0]] ^= round(half_turns) % 2
            elif name == "cx":
                bits[q[1]] ^= bits[q[0]]
            elif name == "swap":
                bits[q[0]], bits[q[1]] = bits[q[1]], bits[q[0]]
            elif name == "ccx":
                bits[q[2]] ^= bits[q[0]] & bits[q[1]]
            else:
                assert name in ("", "OPENQASM", "include", "qreg", "creg", "measure"), line
        return "".join(str(b) for b in reversed(bits))

    def run_one(self, qasm2, shots, engine, observable, params):
        self.counts = {self.outcome(qasm2): shots}
        return super().run_one(qasm2, shots, engine, observable, params)

    def run_batch(self, qasms, shots, engine, observable, params):
        job = super().run_batch(qasms, shots, engine, observable, params)
        for item, qasm2 in zip(job["results"], qasms):
            item["result"]["counts"] = {self.outcome(qasm2): shots}
        return job


def make(stub=None, **kw) -> tuple[ZKSFDevice, StubService]:
    stub = stub or StubService()
    d = ZKSFDevice(wires=kw.pop("wires", 2), shots=kw.pop("shots", 64), token="stub", **kw)
    d._client = stub
    return d, stub


def counts_tape(shots=64, n=2):
    return QuantumScript(
        [qml.Hadamard(0), qml.CNOT([0, 1])], [qml.counts()], shots=shots
    )


# ------------------------------------------------------------------ basics

def test_constructing_a_device_emits_no_deprecation_warning():
    """PennyLane 0.40+ deprecated device-level shots. A warning on every
    construction is what makes a plugin feel unmaintained."""
    from pennylane.exceptions import PennyLaneDeprecationWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", PennyLaneDeprecationWarning)
        ZKSFDevice(wires=2, shots=100, token="x")


def test_registered_under_its_plugin_name():
    d = qml.device("zksf.simulator", wires=2, token="x")
    assert isinstance(d, ZKSFDevice)


def test_counts_pass_through():
    d, _ = make()
    assert d.execute(counts_tape()) == {"00": 30, "11": 34}


def test_probs_normalise():
    d, _ = make()
    tape = QuantumScript([qml.Hadamard(0), qml.CNOT([0, 1])], [qml.probs()], shots=64)
    probs = d.execute(tape)
    assert len(probs) == 4
    assert probs.sum() == pytest.approx(1.0)
    assert probs[0] == pytest.approx(30 / 64)
    assert probs[3] == pytest.approx(34 / 64)


def test_samples_expand_to_one_row_per_shot():
    d, _ = make()
    tape = QuantumScript([qml.Hadamard(0), qml.CNOT([0, 1])], [qml.sample()], shots=64)
    assert d.execute(tape).shape == (64, 2)


def test_error_info_is_available_after_a_run():
    """The reason to use this device over default.qubit."""
    d, _ = make()
    d.execute(counts_tape())
    assert d.error_info() == [{"method": "stub", "truncation_error": 0.0}]


# -------------------------------------------------------------- wire order

def plain(result):
    """Counts, or a list of them, or an array, as values that compare with ==."""
    if isinstance(result, dict):
        return {str(k) if isinstance(k, str) else float(k): int(v) for k, v in result.items()}
    values = np.asarray(result)
    return [plain(r) for r in values] if values.dtype == object else values.tolist()


def same_as_pennylane(ops, measurement, wires, shots=20):
    """Run one circuit here and on PennyLane's own simulator, and compare."""
    tape = QuantumScript(ops, [measurement], shots=shots)
    d, stub = make(BasisService(), wires=wires, shots=shots)
    (ours,) = qml.execute([tape], d, diff_method=None)
    (theirs,) = qml.execute([tape], qml.device("default.qubit", wires=wires), diff_method=None)
    assert plain(ours) == plain(theirs)
    return stub.calls[0]


CIRCUITS = {
    "x on the first wire": [qml.PauliX(0)],
    "x on the last wire": [qml.PauliX(2)],
    "the last wire used first": [qml.PauliX(2), qml.CNOT([2, 1])],
    "every wire, out of order": [qml.PauliX(1), qml.SWAP([1, 2]), qml.CNOT([2, 0])],
    "a toffoli": [qml.PauliX(2), qml.PauliX(0), qml.Toffoli([0, 2, 1]), qml.PauliX(0)],
}


@pytest.mark.parametrize("measure", [qml.counts, qml.probs, qml.sample])
@pytest.mark.parametrize("asked", [None, [0], [2], [0, 1], [1, 2], [2, 0], [2, 1, 0]])
@pytest.mark.parametrize("circuit", list(CIRCUITS))
def test_the_answer_is_the_one_pennylanes_own_simulator_gives(circuit, asked, measure):
    """The service puts the first qubit on the right of an outcome and PennyLane
    puts the first wire on the left. Up to 0.2.1 the service's string was handed
    over as it came, so X on the first of three wires read 001 where PennyLane
    says 100, a measurement's own wires were ignored, and wires first used in
    another order were mixed up. All of it looked like a plausible answer."""
    measurement = measure() if asked is None else measure(wires=asked)
    same_as_pennylane(CIRCUITS[circuit], measurement, wires=3)


@pytest.mark.parametrize(
    "ops,measurement,wires",
    [
        ([qml.PauliX("a"), qml.CNOT(["a", "c"])], qml.counts(), ["a", "b", "c"]),
        ([qml.PauliX("c")], qml.counts(wires=["c", "a"]), ["a", "b", "c"]),
        ([qml.PauliX("a")], qml.counts(), ["c", "b", "a"]),
        ([qml.PauliX(1), qml.CNOT([1, 0]), qml.PauliX(2)], qml.counts(), None),
        ([qml.PauliX("q"), qml.PauliX("a"), qml.CNOT(["q", "a"])], qml.counts(), None),
    ],
)
def test_wires_may_have_names_and_the_device_need_not_list_them(ops, measurement, wires):
    same_as_pennylane(ops, measurement, wires)


def test_counting_an_observable_returns_its_eigenvalues():
    same_as_pennylane([qml.PauliX(1)], qml.counts(qml.PauliZ(1)), wires=2)
    same_as_pennylane([qml.PauliX(1)], qml.sample(qml.PauliZ(0) @ qml.PauliZ(1)), wires=2)


def test_one_shot_has_the_shape_pennylane_gives_it():
    same_as_pennylane([qml.PauliX(1)], qml.sample(wires=1), wires=2, shots=1)
    same_as_pennylane([qml.PauliX(1)], qml.sample(), wires=2, shots=1)


def test_a_register_for_mid_circuit_outcomes_is_not_read_as_a_wire():
    d, _ = make(StubService(counts={"1 01": 64}))
    assert plain(d.execute(counts_tape())) == {"10": 64}


def test_an_idle_wire_is_not_simulated_but_hardware_measures_it():
    """An untouched wire reads 0 on a simulator, and a wider state costs more to
    say so. On a real machine that 0 has an error rate, so it is measured."""
    tape = QuantumScript([qml.PauliX(0), qml.CNOT([0, 3])], [qml.counts()], shots=20)
    for engine, qubits in (("exact.cpu", 2), ("qpu.iqm.garnet", 5)):
        d, stub = make(BasisService(), wires=5, engine=engine)
        assert plain(d.execute(tape)) == {"10010": 20}
        assert f"qreg q[{qubits}];" in stub.calls[0]["qasm"]


# ----------------------------------------------------------------- batching

def test_a_broadcast_parameter_becomes_one_request():
    """`circuit(array_of_angles)` is how a sweep is written. The values used to be
    put into one program as an array, which the service cannot parse."""
    call = same_as_pennylane(
        [qml.RX(np.array([0.0, np.pi, 0.0]), wires=1), qml.CNOT([1, 0])],
        qml.probs(wires=[1, 0]), wires=3,
    )
    assert (call["kind"], call["n"]) == ("batch", 3)


def test_many_tapes_become_one_request():
    """PennyLane hands execute() a sequence whenever it broadcasts. Sending
    those as N separate jobs would throw away the reason to batch."""
    d, stub = make()
    tapes = [counts_tape() for _ in range(5)]
    results = d.execute(tapes)

    assert len(results) == 5
    assert [c["kind"] for c in stub.calls] == ["batch"]
    assert stub.calls[0]["n"] == 5


def test_a_single_tape_uses_the_single_job_endpoint():
    d, stub = make()
    d.execute(counts_tape())
    assert [c["kind"] for c in stub.calls] == ["one"]


def test_a_failed_evaluation_is_reported_not_silently_dropped():
    """A sweep's cost depends on the entanglement each parameter value
    produces, so one binding can fail while the rest succeed."""
    d, _ = make(StubService(fail_indices={1}))
    with pytest.raises(RuntimeError, match="MemoryError"):
        d.execute([counts_tape(), counts_tape(), counts_tape()])


# ------------------------------------------------------------- observables

def test_pauli_string_uses_the_services_wire_order():
    """The service reads Pauli strings rightmost-character-is-wire-0. Getting
    this backwards returns a plausible but wrong number, which is the worst
    kind of bug for this product."""
    assert ZKSFDevice._pauli_terms(qml.PauliZ(0), wires=[0, 1, 2]) == [[1.0, "IIZ"]]
    assert ZKSFDevice._pauli_terms(qml.PauliX(2), wires=[0, 1, 2]) == [[1.0, "XII"]]
    assert ZKSFDevice._pauli_terms(qml.PauliZ(0) @ qml.PauliZ(1), wires=[0, 1]) == [[1.0, "ZZ"]]
    assert ZKSFDevice._pauli_terms(qml.PauliZ("b"), wires=["a", "b"]) == [[1.0, "ZI"]]


def test_expectation_is_returned_and_the_observable_is_sent():
    d, stub = make(StubService(expectation=1.0))
    tape = QuantumScript(
        [qml.Hadamard(0), qml.CNOT([0, 1])],
        [qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))],
        shots=64,
    )
    assert d.execute(tape) == pytest.approx(1.0)
    assert stub.calls[0]["observable"] == [[1.0, "ZZ"]]


def gates(qasm2: str) -> list[str]:
    skip = ("OPENQASM", "include", "qreg", "creg", "measure")
    return [line for line in qasm2.splitlines() if line and not line.startswith(skip)]


def expval_request(ops, observable, wires=3):
    d, stub = make(StubService(expectation=0.5), wires=wires)
    d.execute(QuantumScript(ops, [qml.expval(observable)], shots=64))
    return gates(stub.calls[0]["qasm"]), stub.calls[0]["observable"]


def test_an_observable_is_sent_and_not_also_rotated_into_the_circuit():
    """The service works in the observable's own basis. The program used to carry
    PennyLane's basis change as well, so <X> came back as the value of something
    else, and a sum of observables was refused for a gate OpenQASM 2 lacks."""
    assert expval_request([qml.RX(0.3, 0)], qml.PauliX(0)) == (
        ["rx(0.3) q[0];"], [[1.0, "X"]]
    )
    program, terms = expval_request(
        [qml.RX(0.3, 0), qml.CNOT([0, 1])],
        0.5 * qml.PauliX(0) @ qml.PauliX(1) - 0.7 * qml.PauliZ(2) + 0.2 * qml.PauliY(1),
    )
    assert program == ["rx(0.3) q[0];", "cx q[0],q[1];"]
    assert sorted(terms) == [[-0.7, "ZII"], [0.2, "IYI"], [0.5, "IXX"]]


def test_an_observable_follows_its_wire_when_wires_are_used_out_of_order():
    program, terms = expval_request([qml.RX(0.3, 1), qml.CNOT([1, 0])], qml.PauliZ(1), 2)
    assert program == ["rx(0.3) q[1];", "cx q[1],q[0];"]
    assert terms == [[1.0, "ZI"]]


def test_a_batch_shares_one_observable_on_the_same_qubits_throughout():
    d, stub = make(StubService(expectation=0.5), wires=3)
    d.execute([
        QuantumScript([qml.RX(0.3, w)], [qml.expval(qml.PauliZ(0))], shots=64) for w in (0, 2)
    ])
    assert [gates(q) for q in stub.calls[0]["qasm"]] == [["rx(0.3) q[0];"], ["rx(0.3) q[1];"]]
    assert stub.calls[0]["observable"] == [[1.0, "IZ"]]


def test_a_global_phase_is_left_out():
    """No measurement can see it and OpenQASM 2 has no statement for it, so any
    template that carries one was refused, Grover's operator among them."""
    d, stub = make(StubService(counts={"00": 64}))
    d.execute(QuantumScript([qml.Hadamard(0), qml.GlobalPhase(0.3), qml.CNOT([0, 1])],
                            [qml.counts()], shots=64))
    assert gates(stub.calls[0]["qasm"]) == ["h q[0];", "cx q[0],q[1];"]


def test_an_unpinned_device_routes_expectations_to_an_expectation_engine():
    """qml.expval is how most PennyLane code is written, and the router's
    default returns counts, so leaving this alone would fail the common case."""
    d, stub = make(StubService(expectation=1.0))
    tape = QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))], shots=64)
    d.execute(tape)
    assert stub.calls[0]["engine"] == "pauli.cpu"


def test_expval_on_a_counts_only_engine_is_refused_not_faked():
    """An expectation of 0.0 is a plausible answer, so a fabricated one is
    indistinguishable from a real result."""
    d, _ = make(engine="exact.cpu")
    tape = QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))], shots=64)
    with pytest.raises(ValueError, match="not expectation values"):
        d.execute(tape)


def test_a_missing_expectation_raises_rather_than_returning_zero():
    d, _ = make(StubService(expectation=None), engine="pauli.cpu")
    tape = QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))], shots=64)
    with pytest.raises(RuntimeError, match="no expectation value"):
        d.execute(tape)


# --------------------------------------------------------------- refusals

def test_an_oversized_circuit_is_refused_before_it_is_billed():
    d, stub = make(wires=40, engine="exact.cpu")
    tape = QuantumScript([qml.Hadamard(i) for i in range(40)], [qml.counts()], shots=10)
    with pytest.raises(ValueError, match="up to 29 qubits"):
        d.execute(tape)
    assert stub.calls == [], "nothing was sent"


@pytest.mark.parametrize(
    "tape,error",
    [
        (QuantumScript([qml.PauliX(60)], [qml.counts()], shots=10), WireError),
        (QuantumScript([qml.PauliX(0)], [qml.probs()], shots=10), ValueError),
        (QuantumScript([qml.PauliX(0)], [qml.counts()], shots=(10, 20)), NotImplementedError),
    ],
    ids=["a wire the device does not have", "2**60 probabilities", "two shot counts"],
)
def test_what_cannot_be_answered_is_refused_before_it_is_billed(tape, error):
    d, stub = make(wires=60)
    with pytest.raises(error):
        d.execute(tape)
    assert stub.calls == [], "nothing was sent"


def test_an_outcome_of_a_measurement_in_the_middle_is_refused():
    with qml.queuing.AnnotatedQueue() as q:
        qml.PauliX(0)
        qml.counts(qml.measure(0))
    d, stub = make()
    with pytest.raises(NotImplementedError, match="middle of the circuit"):
        d.execute(QuantumScript.from_queue(q, shots=10))
    assert stub.calls == [], "nothing was sent"


@pytest.mark.parametrize(
    "engine,ceiling",
    [("exact.cpu", 29), ("exact.gpu", 32), ("exact.tpu", 29), ("mps.aer.cpu", 63), ("noisy.cpu", 29)],
)
def test_a_simulator_runs_up_to_the_services_own_ceiling(engine, ceiling):
    """Checked against the service's code on 27 Dec 2026. A lower number here
    refuses circuits the service runs, and a higher one lets a circuit leave
    that the service will refuse."""
    wide = QuantumScript([qml.PauliX(i) for i in range(ceiling)], [qml.counts()], shots=10)
    d, stub = make(BasisService(), wires=70, engine=engine)
    assert plain(d.execute(wide)) == {"1" * ceiling + "0" * (70 - ceiling): 10}
    assert stub.calls[0]["engine"] == engine
    too_wide = QuantumScript([qml.PauliX(i) for i in range(ceiling + 1)], [qml.counts()], shots=10)
    with pytest.raises(ValueError, match=f"up to {ceiling} qubits"):
        d.execute(too_wide)
    assert len(stub.calls) == 1, "nothing more was sent"


def test_a_tpu_job_is_waited_for():
    """It creates a machine of its own first. Giving up at ten minutes would leave
    a job that still runs and is still billed."""
    assert ZKSFDevice(wires=2, token="x")._client._timeout == 600.0
    assert ZKSFDevice(wires=2, token="x", engine="exact.tpu")._client._timeout == 1800.0
    assert ZKSFDevice(wires=2, token="x", engine="exact.tpu", timeout=60)._client._timeout == 60


def waiting(monkeypatch, *answers):
    """A client whose reads of one job get these answers in turn, the last one for
    good: a status, an HTTP error code, or an exception."""
    from pennylane_zksf import _client

    left, reads, slept = list(answers), [], []
    monkeypatch.setattr(_client.time, "sleep", slept.append)

    def respond(request):
        if request.method == "POST":
            return httpx.Response(200, json={"id": "job-1", "status": "queued"})
        reads.append(request.url.path)
        answer = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer, text="not today")
        return httpx.Response(200, json={"id": "job-1", "status": answer, "result": {}})

    client = _client.ServiceClient(token="x")
    client._http = httpx.Client(base_url="https://service.test", transport=httpx.MockTransport(respond))
    return client, reads, slept


@pytest.mark.parametrize(
    "dropped",
    [httpx.ConnectError("reset"), httpx.ReadTimeout("slow"),
     httpx.RemoteProtocolError("Server disconnected without sending a response"), 500, 502, 503],
    ids=repr,
)
def test_a_dropped_read_does_not_lose_the_job(monkeypatch, dropped):
    """A TPU job is waited on for minutes, hundreds of reads. It runs and is billed
    whether or not one of them fails."""
    client, reads, _ = waiting(monkeypatch, "running", dropped, dropped, "running", "done")
    assert client.run_one("qasm", 10, "exact.tpu", None, {})["status"] == "done"
    assert reads == ["/jobs/job-1"] * 5


def test_a_connection_that_stays_down_names_the_job(monkeypatch):
    client, reads, slept = waiting(monkeypatch, "running", httpx.ConnectError("down"))
    with pytest.raises(ConnectionLost, match="job-1") as raised:
        client.run_one("qasm", 10, "exact.tpu", None, {})
    assert raised.value.job_id == "job-1"
    assert len(reads) == 7 and 45 < sum(slept) < 60, "about a minute of trying"


def test_an_answer_is_not_asked_for_again(monkeypatch):
    client, reads, _ = waiting(monkeypatch, 404)
    with pytest.raises(httpx.HTTPStatusError):
        client.run_one("qasm", 10, "exact.tpu", None, {})
    assert len(reads) == 1


def test_an_unknown_engine_is_refused_at_construction():
    with pytest.raises(ValueError, match="unknown engine"):
        ZKSFDevice(wires=2, engine="no.such.engine", token="x")


def test_an_unsupported_measurement_says_what_does_work():
    d, _ = make()
    tape = QuantumScript([qml.Hadamard(0)], [qml.var(qml.PauliZ(0))], shots=64)
    with pytest.raises(NotImplementedError, match="qml.counts"):
        d.execute(tape)


def test_mismatched_shots_in_a_batch_are_refused():
    """One request carries one shot count; silently using the first tape's
    would return results nobody asked for."""
    d, _ = make()
    with pytest.raises(ValueError, match="one shot count"):
        d.execute([counts_tape(shots=64), counts_tape(shots=128)])


def test_derivatives_are_declined_rather_than_faked():
    """Each execution is a billed cloud job, so parameter-shift through it
    would spend the user's money without them seeing it."""
    assert ZKSFDevice(wires=2, token="x").supports_derivatives() is False


# ------------------------------------------------------- real hardware

@pytest.mark.parametrize(
    "engine,ceiling",
    [
        ("qpu.rigetti", 108),
        ("qpu.ionq", 36),
        ("qpu.iqm.emerald", 54),
        ("qpu.iqm.garnet", 20),
        ("qpu.aqt.ibex", 12),
    ],
)
def test_every_gate_qpu_is_reachable(engine, ceiling):
    """Real hardware must be nameable from PennyLane.

    The constructor validates `engine` against ENGINE_LIMITS, and that table
    once listed only the simulators, so naming any processor raised "unknown
    engine" and a PennyLane user had no route to a QPU at all. That is the
    wrong way round: PennyLane is the framework people reach for because of
    variational work, and variational work is what eventually wants hardware.

    Parameterised one per device so a failure names the processor that went
    missing rather than reporting that a set comparison failed.
    """
    d = ZKSFDevice(wires=2, engine=engine, token="x")
    assert d._engine == engine
    assert ENGINE_LIMITS[engine] == ceiling, f"{engine} ceiling drifted"


def test_hardware_engines_and_the_limits_table_agree():
    """HARDWARE_ENGINES is a hand-maintained subset, so pin it to the table.

    Guards the failure this change is about: an engine added to ENGINE_LIMITS
    but forgotten in HARDWARE_ENGINES, or the reverse.
    """
    assert HARDWARE_ENGINES <= set(ENGINE_LIMITS), (
        f"{HARDWARE_ENGINES - set(ENGINE_LIMITS)} is claimed as hardware but is "
        f"not a known engine, so it cannot be named"
    )
    by_prefix = {e for e in ENGINE_LIMITS if e and e.startswith("qpu.")}
    assert by_prefix == HARDWARE_ENGINES, f"drifted: {by_prefix ^ HARDWARE_ENGINES}"
