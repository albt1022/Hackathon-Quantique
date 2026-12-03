"""
Grover popcount-sieve on Alice & Bob's logical cat-qubit emulator (Felis)
+ cost estimation of our full-size Qualtran QROAM results.

Part 1: a reduced sieve instance (Qualtran QROAMClean lookup + popcount<=1
        oracle + diffusion) is transpiled and run on the Felis logical
        backends; we report CCX/CX counts, depth, duration, success prob.
Part 2: our Qualtran Grover-iteration costs (qsieve-sim-results.md, sec. 3/5)
        are costed with the emulator's per-cycle gate time and logical error.

Requirements (inside the Felis uv env):  uv pip install qualtran
Tested with qiskit-alice-bob-provider 1.2.0 and 3.5.0.

Shared machine: noisy emulation of 13 qubits takes ~0.15 s/shot on 2 threads
-> keep SHOTS around 2000.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')      # shared 12-vCPU machine
import math
import time
import warnings
warnings.filterwarnings('ignore')

import cirq
import numpy as np
from qiskit import QuantumCircuit, transpile
from qualtran.bloqs.data_loading.qroam_clean import QROAMClean
from qualtran.resource_counting import get_cost_value, QECGatesCost
from qualtran._infra.gate_with_registers import get_named_qubits
from qiskit_alice_bob_provider import AliceBobLocalProvider
from qiskit_alice_bob_provider.processor.logical_cat import (
    _discrete_gate_time, _1q_logical_error)

SHOTS = 2000
BACKENDS = ['EMU:40Q:LOGICAL_NOISELESS', 'EMU:40Q:LOGICAL_TARGET', 'EMU:15Q:LOGICAL_EARLY']


# ---------------------------------------------------------------------------
# Qualtran bloq -> Qiskit circuit in the Felis logical gate set
# ---------------------------------------------------------------------------
def bloq_to_qiskit(bloq):
    """Flatten a Qualtran bloq down to gates Felis runs natively.
    And / And^dagger -> CCX (unitary uncompute), CSwapApprox -> CSWAP.
    Returns (QuantumCircuit, {register name: [qubit indices]})."""
    keep_as_leaf = ('TwoBitCSwap', 'CSwap', 'CSwapApprox', 'And', 'Toffoli')
    cb = bloq.as_composite_bloq().flatten(
        pred=lambda bi: type(bi.bloq).__name__ not in keep_as_leaf)
    in_q = get_named_qubits(bloq.signature.lefts())
    circ, out_q = cb.to_cirq_circuit_and_quregs(**in_q)

    qubits = sorted(circ.all_qubits(), key=str)
    for arr in list(in_q.values()) + list(out_q.values()):
        for q in arr.flatten():
            if q not in qubits:
                qubits.append(q)
    idx = {q: i for i, q in enumerate(qubits)}
    regs = {k: [idx[q] for q in v.flatten()] for k, v in out_q.items()}

    qc = QuantumCircuit(len(qubits))
    for op in circ.all_operations():
        g, qs = op.gate, [idx[q] for q in op.qubits]
        s, name = str(g), type(getattr(g, 'bloq', g)).__name__
        if isinstance(g, cirq.CXPowGate) and g.exponent == 1:
            qc.cx(*qs)
        elif isinstance(g, cirq.CZPowGate) and g.exponent == 1:
            qc.cz(*qs)
        elif isinstance(g, cirq.HPowGate) and g.exponent == 1:
            qc.h(*qs)
        elif isinstance(g, cirq.XPowGate) and g.exponent == 1:
            qc.x(*qs)
        elif isinstance(g, cirq.ZPowGate):
            {1: qc.z, 0.5: qc.s, 1.5: qc.sdg, 0.25: qc.t, 1.75: qc.tdg}[g.exponent % 2](*qs)
        elif isinstance(g, cirq.CCXPowGate) and g.exponent == 1:
            qc.ccx(*qs)
        elif isinstance(g, cirq.CSwapGate) or 'CSwap' in s or 'CSwap' in name:
            m = (len(qs) - 1) // 2
            for i in range(m):
                qc.cswap(qs[0], qs[1 + i], qs[1 + m + i])
        elif s.startswith('And') or name == 'And':
            b = getattr(g, 'bloq', g)
            cv = (getattr(b, 'cv1', 1), getattr(b, 'cv2', 1))
            flips = [c for c, v in zip(qs[:2], cv) if v == 0]
            for c in flips: qc.x(c)
            qc.ccx(*qs)
            for c in flips: qc.x(c)
        elif isinstance(g, cirq.MeasurementGate):
            continue
        else:
            raise NotImplementedError(f'unmapped gate {s}')
    return qc, regs


# ---------------------------------------------------------------------------
# Part 1 - reduced sieve instance on the emulator
# ---------------------------------------------------------------------------
# List of N = 8 vectors with b = 3-bit hashes h(v_i); query hash h(u).
# Mark i  <=>  popcount(h(u) xor h(v_i)) <= 1  <=>  NOT MAJ(x0, x1, x2).
LOG_N, B = 3, 3
H_U = 0b101
DATA = np.array([0b010, 0b111, 0b000, 0b110, 0b011, 0b100, 0b010, 0b001])
GOOD = [i for i, h in enumerate(DATA) if bin(int(h) ^ H_U).count('1') <= 1]

lookup = QROAMClean.build_from_data(DATA, target_bitsizes=(B,), log_block_sizes=(0,))
LOOKUP, REGS = bloq_to_qiskit(lookup)
SEL, TGT = REGS['selection'], REGS['target0_']
ANC = LOOKUP.num_qubits                    # majority ancilla
NQ = LOOKUP.num_qubits + 1


def oracle():
    qc = QuantumCircuit(NQ)
    qc.compose(LOOKUP, range(LOOKUP.num_qubits), inplace=True)       # |i>|0> -> |i>|h_i>
    xs = [TGT[j] for j in range(B) if (H_U >> (B - 1 - j)) & 1]      # xor h(u)
    for q in xs: qc.x(q)
    t0, t1, t2 = TGT
    qc.ccx(t0, t1, ANC); qc.ccx(t0, t2, ANC); qc.ccx(t1, t2, ANC)    # ANC = MAJ
    qc.x(ANC); qc.z(ANC); qc.x(ANC)                                  # phase -1 iff MAJ = 0
    qc.ccx(t1, t2, ANC); qc.ccx(t0, t2, ANC); qc.ccx(t0, t1, ANC)
    for q in xs: qc.x(q)
    qc.compose(LOOKUP.inverse(), range(LOOKUP.num_qubits), inplace=True)  # unlookup
    return qc


def diffusion():
    qc = QuantumCircuit(NQ)
    qc.h(SEL); qc.x(SEL)
    qc.h(SEL[-1]); qc.ccx(SEL[0], SEL[1], SEL[2]); qc.h(SEL[-1])
    qc.x(SEL); qc.h(SEL)
    return qc


def grover_circuit():
    m = len(GOOD)
    its = max(1, round(math.pi / 4 * math.sqrt(2 ** LOG_N / m) - 0.5))
    qc = QuantumCircuit(NQ, LOG_N)
    qc.h(SEL)
    for _ in range(its):
        qc.compose(oracle(), inplace=True)
        qc.compose(diffusion(), inplace=True)
    qc.measure(SEL, range(LOG_N))
    p_ideal = math.sin((2 * its + 1) * math.asin(math.sqrt(m / 2 ** LOG_N))) ** 2
    return qc, its, p_ideal


def run_reduced(shots=SHOTS):
    circ, its, p_ideal = grover_circuit()
    print(f'Reduced instance: N={2**LOG_N}, b={B}, solutions={GOOD}, iterations={its}')
    print('Qualtran QROAM lookup cost:', get_cost_value(lookup, QECGatesCost()))
    print(f'Logical qubits: {NQ} | ideal success probability: {p_ideal:.4f}\n')
    prov = AliceBobLocalProvider()
    print(f'{"backend":28s} {"CCX":>4s} {"CX":>4s} {"depth":>6s} {"time/shot":>10s} {"P(success)":>10s}')
    for name in BACKENDS:
        be = prov.get_backend(name)
        tq = transpile(circ, be, seed_transpiler=0)
        ops = tq.count_ops()
        depth = tq.depth(lambda i: i.operation.name not in ('delay', 'barrier'))
        t0 = time.time()
        counts = be.run(tq, shots=shots).result().get_counts()
        # clbit k <- SEL[k] (big-endian address): reverse Qiskit's bitstring
        p = sum(v for k, v in counts.items() if int(k[::-1], 2) in GOOD) / shots
        print(f'{name:28s} {ops.get("ccx", 0):4d} {ops.get("cx", 0):4d} {depth:6d} '
              f'{tq.duration * be.dt * 1e3:8.2f}ms {p:10.3f}   (sim {time.time() - t0:.0f}s)')


# ---------------------------------------------------------------------------
# Part 2 - full-size Qualtran QROAM results costed with emulator parameters
# ---------------------------------------------------------------------------
# log2N: (logical qubits, Toffolis/iter, Toffoli depth/iter, Grover iterations)
QUALTRAN_QROAM = {
    20: (1.66e4, 3.48e4, 3.29e4, 512),
    40: (1.67e7, 3.56e7, 3.36e7, 5.24e5),
    64: (6.85e10, 1.46e11, 1.37e11, 2 ** 31),
}


def human_time(s):
    for unit, k in (('yr', 3.156e7), ('d', 86400), ('h', 3600), ('min', 60), ('s', 1)):
        if s >= k:
            return f'{s / k:.3g} {unit}'
    return f'{s * 1e3:.3g} ms'


def cost_full_size():
    builders = AliceBobLocalProvider()._backend_builders
    for name in ('EMU:40Q:LOGICAL_TARGET', 'EMU:15Q:LOGICAL_EARLY'):
        kw = builders[name].keywords
        d, k1, k2, nbar = kw['distance'], kw['kappa_1'], kw['kappa_2'], kw['average_nb_photons']
        tau = _discrete_gate_time(d=d, k2=k2)                           # s per logical gate
        p = sum(_1q_logical_error(d=d, nbar=nbar, k1=k1, k2=k2).values())  # per qubit per cycle
        print(f'\n{name}: d={d}, nbar={nbar}, cycle={tau * 1e6:.3g} us, '
              f'p/qubit/cycle={p:.3g}, p(CCX)~{3 * p:.3g}')
        print(f'{"log2N":>5s} {"log.qubits":>10s} {"Tof/iter":>9s} {"Tdepth/it":>9s} {"iters":>8s} '
              f'{"Tof total":>9s} {"Tdepth tot":>10s} {"time":>12s} {"exp.errors":>10s} {"P(ok)":>6s}')
        for logN, (Q, tof, tdepth, iters) in QUALTRAN_QROAM.items():
            depth_tot = tdepth * iters
            errors = Q * depth_tot * p          # every qubit errs each cycle (idle incl.)
            print(f'{logN:5d} {Q:10.3g} {tof:9.3g} {tdepth:9.3g} {iters:8.3g} {tof * iters:9.3g} '
                  f'{depth_tot:10.3g} {human_time(depth_tot * tau):>12s} {errors:10.3g} '
                  f'{math.exp(-errors):6.3f}')
    print('\nTime = total Toffoli depth x cycle time: a lower bound (CNOT fan-outs assumed parallel).')


if __name__ == '__main__':
    run_reduced()
    cost_full_size()
