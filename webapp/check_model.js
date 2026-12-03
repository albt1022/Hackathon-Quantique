// Cross-checks of the estimator model against our own results (node check_model.js)
const M = require('./model.js'); const L2 = Math.log2;
let ph = M.physical('cat', 1.66e4, L2(1.66e4 * 512 * 3.29e4), 60);
console.log('Felis cat model, log2N=20 QROAM search: d =', ph.d, 'nbar =', ph.nbar, '(our Felis table: d = 13, nbar = 19.8)');
ph = M.physical('surface', 540, L2(540 * 512 * 106), 60);
console.log('Surface code, log2N=20 unit-QRAM search: d =', ph.d, '(our GE19 table: d = 19)');
const o = {algo: 'qenum', beta: 96, mem: 'free', K: 0, tree: 'ours', walk: 'opt'}, L = M.logical(o);
ph = M.physical('cat', L.q, L2(L.q) + L.lCoh + L2(L.depth), 60);
console.log('Quantum enumeration n=96 on cat qubits: 10^' + ((L.lW + L2(L.depth) + L2(ph.tLayer)) / L2(10)).toFixed(1) + ' s (our qenum run: 10^16.2 s)');
