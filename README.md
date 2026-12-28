# pennylane-zksf

[![CI](https://github.com/official-dvl/pennylane-zksf/actions/workflows/ci.yml/badge.svg)](https://github.com/official-dvl/pennylane-zksf/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pennylane-zksf.svg?v=3)](https://pypi.org/project/pennylane-zksf/)
[![Python](https://img.shields.io/pypi/pyversions/pennylane-zksf.svg?v=3)](https://pypi.org/project/pennylane-zksf/)
[![PennyLane](https://img.shields.io/badge/PennyLane-%E2%89%A5%200.42-2D7FF9?logo=pennylane&logoColor=white)](https://github.com/PennyLaneAI/pennylane)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21851380-blue.svg)](https://doi.org/10.5281/zenodo.21851380)
[![Quantum computing mobile app on Google Play](https://img.shields.io/badge/Mobile_app-Google_Play-34A853?logo=googleplay&logoColor=white)](https://play.google.com/store/apps/details?id=com.quantumcomputing.app)

A PennyLane device for the [ZKSF](https://zksf.org) quantum simulation service.

Run PennyLane circuits past the ~30-qubit statevector wall, and get an accuracy
statement with every approximate result rather than a bare number.

```bash
pip install pennylane-zksf
```

```python
import pennylane as qml

dev = qml.device("zksf.simulator", wires=3, shots=1024, token=YOUR_TOKEN)

@qml.qnode(dev)
def ghz():
    qml.Hadamard(0)
    qml.CNOT([0, 1])
    qml.CNOT([1, 2])
    return qml.counts()

ghz()              # {'000': 512, '111': 512}
dev.error_info()   # how far that result can be from the truth
```

Your token is an API key: create one under Profile at
[app.zksf.org](https://app.zksf.org). It can also come from the `ZKSF_TOKEN`
environment variable.

## Why run here

`default.qubit` is faster for small circuits and costs nothing, so use it. This
device is for the two things it cannot do:

- **Reach.** Stabilizer circuits at thousands of qubits, tensor networks past
  100, Pauli propagation for expectation values at ~200. An exact statevector
  stops around 30 because the memory doubles per qubit.
- **Evidence.** An approximate run says how far it can be from the truth, under
  the open [ZCC-v0.1](https://zksf.org/quantum-computing-certification/)
  protocol: a convergence check, or a bound measured in the run itself. A
  finished job can be exported as a certificate that anyone can check with
  [`zcc-verify`](https://pypi.org/project/zcc-verify/) without an account and
  without calling this service. Only a `noisy.cpu` run cannot: its noise is the
  intended result.

## Engines

Leave `engine` unset and a rule-based router picks the cheapest one that fits.
Name it to pin the choice:

| engine | qubits | returns |
|---|---|---|
| `exact.cpu` | 29 | counts, exact |
| `exact.gpu` | 32 | counts, exact |
| `exact.tpu` | 29 | counts, exact, on a Google TPU in single precision |
| `clifford` | 5000 | counts, exact (Clifford gates only) |
| `mps.quimb.cpu` | 128 | counts, with a convergence check, or a measured error bound (`certified=True`) |
| `mps.aer.cpu` | 63 | counts, for cross-checking; no error figure |
| `pauli.cpu` | 200 | expectation values only, with an error bound |
| `noisy.cpu` | 29 | counts, with device-noise modelling |

An oversized circuit is refused before it is submitted, not after it is billed.

Any other keyword goes to the engine. This one asks for the measured bound:

```python
dev = qml.device("zksf.simulator", wires=60, shots=1000,
                 engine="mps.quimb.cpu", certified=True, token=TOKEN)
```

### Google TPU

`exact.tpu` is never chosen for you, so name it:

```python
dev = qml.device("zksf.simulator", wires=26, shots=1000,
                 engine="exact.tpu", token=TOKEN)
```

It measures at the end of the circuit only. Single precision adds a relative
error of order 1e-7 per gate, far below shot noise. Every request creates a
machine of its own and deletes it afterwards, about four minutes for a small
circuit, so the device waits up to 30 minutes here and 10 elsewhere; pass
`timeout=` in seconds to change that. A job that outlives the wait still runs and
is still billed.

The price is $0.25 per task for the machine's first 480 seconds, start-up
included, then $1.85 per chip-hour by the second. A sweep sent as one batch is
one task on one machine.

### Real quantum hardware

Name a processor the same way. These run on the machine rather than a model of
it, and are billed at the provider's list price:

| engine | qubits | processor |
|---|---|---|
| `qpu.rigetti` | 108 | Rigetti Cepheus-1-108Q, superconducting |
| `qpu.iqm.emerald` | 54 | IQM Emerald, superconducting |
| `qpu.ionq` | 36 | IonQ Forte Enterprise 1, trapped ion |
| `qpu.iqm.garnet` | 20 | IQM Garnet, superconducting |
| `qpu.aqt.ibex` | 12 | AQT IBEX Q1, trapped ion |

```python
dev = qml.device("zksf.simulator", wires=2, shots=1000,
                 engine="qpu.iqm.garnet", token=TOKEN)
```

Hardware results carry a ZHF-v0.1 fidelity rather than a simulation error bound,
readable through `dev.error_info()` like any other run. The service also offers
neutral-atom and photonic processors, which take pulse sequences and linear
optics rather than gate circuits, so they are reachable from `qsim-sdk` and not
from a PennyLane device.

## Batching

PennyLane hands `execute` a sequence of tapes whenever it broadcasts or
differentiates. Those go to the service as **one request**, not one per tape:

```python
from pennylane.tape import QuantumScript

tapes = [QuantumScript(ops(v), [qml.counts()], shots=1024) for v in values]
dev.execute(tapes)      # one round trip
```

This matters more than it looks. A round trip to the service is on the order of
a second, so a sweep issued one point at a time spends most of its wall clock
waiting rather than simulating.

## Measurements

`qml.counts`, `qml.sample`, `qml.probs` and `qml.expval` of a Pauli observable.
One measurement per circuit. Outcomes are in PennyLane's own order, first wire on
the left, and a measurement that names its wires returns those wires.

`qml.expval` needs an engine that computes expectation values, so an unpinned
device routes those runs to `pauli.cpu`. Pinning a counts-only engine and asking
for an expectation raises rather than returning a plausible-looking zero.

### If you used 0.2.1 or earlier

Those versions wrote an outcome with the wires in reverse and left idle wires
out, ignored `wires=` on a measurement, and gave wrong values for `qml.expval` of
X or Y, and of Z when the wires were first used out of order. From 0.3.0 the
answers match PennyLane's own `default.qubit`. Remove any reversal you added to
your code, and repeat the runs this affects.

## No gradients

`supports_derivatives()` returns `False`, deliberately. Each execution is a
billed cloud job, so differentiating through it would issue shifted tapes and
spend money without the cost being visible. PennyLane falls back to its own
gradient handling. Compute gradients on a local device and use this one for the
runs that need the reach or the bound.

## Links

- Service and documentation: [zksf.org](https://zksf.org) · [docs](https://zksf.org/docs/)
- Certification protocol: [zksf.org/quantum-computing-certification](https://zksf.org/quantum-computing-certification/)
- Specification paper: [doi.org/10.5281/zenodo.21851380](https://doi.org/10.5281/zenodo.21851380)
- Python client: [`qsim-sdk`](https://pypi.org/project/qsim-sdk/) · Qiskit provider: [`qiskit-zksf`](https://pypi.org/project/qiskit-zksf/) · Certificate checker: [`zcc-verify`](https://pypi.org/project/zcc-verify/)

## Licence

MIT
