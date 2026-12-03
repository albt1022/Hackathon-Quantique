// Quantum lattice-attack cost & date model (Sorbonne QI, Quantum Defense Hackathon 2026)
// Pure functions; shared by the page and by the node tests.
const L2 = Math.log2, LN2 = Math.LN2;
const B = 255;                 // sketch bits per vector (popcount oracle, our Qualtran circuits)
const EPS = 0.01;              // failure budget per coherent block
const BYTES_PER_VEC = 64;      // classical list storage per vector (G6K order of magnitude)

const ALGOS = {
  grover_nv:  {name:'Grover NV 2-sieve (our simulator)', kind:'sieve', eq:0.3112, ecl:0.415,  list:0.2075, r:0.2075, S:0, om:1, qm:1,
               ref:'Laarhoven 2015; our qsieve-sim (Grover over the whole list)'},
  grover_lsf: {name:'Grover 2-sieve with LSF buckets', kind:'sieve', eq:0.2653, ecl:0.2925, list:0.2075, r:0.0578, S:0, om:1, qm:1,
               ref:'Laarhoven 2016; QRAM 2^0.0578d per CL21 Fig. 5'},
  qwalk:      {name:'Quantum-walk 2-sieve', kind:'sieve', eq:0.2570, ecl:0.2925, list:0.2075, r:0.0767, S:0.0495, om:1, qm:1,
               ref:'Chailloux–Loyer 2021, Thm 1 (BCSS23: 0.2563)'},
  q3tuple:    {name:'Quantum 3-tuple sieve', kind:'sieve', eq:0.2846, ecl:0.3383, list:0.1887, r:0.1887, S:0, om:2, qm:1.5,
               ref:'Engelberts et al. 2025 (CRYPTO 2026); classical 3-sieve 0.3383 (CL23)'},
  qenum:      {name:'Quantum enumeration (backtracking)', kind:'enum',
               ref:'Montanaro 2018 / Aono–Nguyen–Shen 2018; our circuits (Felis)'}
};

// log2 of enumeration tree size (nodes) for one SVP call in dimension b
const TREES = {
  abf20: {name:'Pruned enumeration, ABF+20 fit', f:b=>b*L2(b)/8-0.547*b+10.4},
  cn11:  {name:'BKZ 2.0 enumeration, CN11 fit', f:b=>0.18728*b*L2(b)-1.019*b+16.10},
  ours:  {name:'Our runs (BKZ-20, no pruning)', f:b=>0.7655*b*L2(b)-4.6326*b+39.80}
};

const CONSTS = {core:{name:'None (core-SVP)', K:0}, ours:{name:'Our runs (2^6.6)', K:6.6},
                record:{name:'SVP-180 record (2^14.4)', K:14.4}};

// Memory access cost added per access to r cells (log2 r given as lr)
// returns {depth, tof, q}
function memAccess(model, lr, quantumData){
  const r = 2**lr;
  switch(model){
    case 'free':  return {depth:0, tof:0, q:0};
    case 'bb':    return {depth:2*lr, tof:2*lr, q:r};
    case 'cube':  return {depth:2**(lr/3), tof:2**(lr/3), q:0};
    case 'qroam': if(quantumData) return {depth:2*r, tof:2*r*B, q:0};
                  return {depth:1.9*Math.sqrt(r*B), tof:2*Math.sqrt(r*B), q:Math.sqrt(r*B)};
    case 'qrom':  return {depth:2*r, tof:2*r, q:quantumData?0:lr};
  }
}
const MEMS = {free:'Free QRAM (unit cost)', bb:'Bucket-brigade QRAM (log depth, r routers)',
  cube:'QRAM at cost r^(1/3)', qroam:'Circuit QRAM: QROAM (classical) / swap network (quantum data)', qrom:'Circuit QROM (linear)'};

// Logical requirements for one SVP call. o = {algo, beta, mem, K, tree, walk}
function logical(o){
  const a = ALGOS[o.algo], b = o.beta;
  if(a.kind==='sieve'){
    const lr = a.r*b + (a.r===a.list ? L2(3.2) : 0);
    const lW = a.eq*b + o.K;                        // log2 iterations / walk steps
    const lCoh = Math.max(0,(a.eq-a.list)*b);       // iterations per coherent block
    const m = memAccess(o.mem, lr, false);
    let depth = a.om*(86+lr) + a.om*m.depth, tof = a.om*(253+lr) + a.om*m.tof, q = a.qm*(520+lr) + m.q;
    if(a.S){                                        // walk vertex held in quantum memory, read+write per step
      const lS = a.S*b, mq = memAccess(o.mem, lS, true);
      depth += 2*mq.depth; tof += 2*mq.tof; q += 2**lS*B + mq.q;
    }
    return {kind:'sieve', lW, lCoh, depth, tof, q, lr, lS:a.S?a.S*b:null,
            lMem: a.list*b+L2(3.2)+L2(BYTES_PER_VEC)};
  }
  const lT = TREES[o.tree].f(b) + 3;                // +3: padded tree (our circuits)
  let lW = 5 + 0.5*(lT + L2(b)) + L2(L2(b));        // 32·sqrt(T n)·log n walk steps
  if(o.walk==='cons') lW = 5 + 0.5*(lT + L2(b)) + L2(79*b);
  return {kind:'enum', lW, lCoh:lW, depth:7.5e3*b**0.93, tof:7.5e3*b**0.93, q:25*b**1.64,
          lT:lT-3, lMem: L2(b*b*8)};
}

// Classical comparators: log2 seconds on `cores` core-equivalents
function classical(o, cores){
  const b = o.beta, a = ALGOS[o.algo];
  const best = 0.2925*b + o.K + L2(1e-9) - L2(cores);       // BDGL 2-sieve, 1 ns per test per core
  let same = null;
  if(a.kind==='sieve') same = a.ecl*b + o.K + L2(1e-9) - L2(cores);
  else same = TREES[o.tree].f(b) + L2(13.5e-9) - L2(cores);  // 13.5 ns per node (measured)
  return {best, same, lMemBest: 0.2075*b + L2(3.2) + L2(BYTES_PER_VEC)};
}

// Physical layer: choose code distance for a coherent block of volume Q·D layers
const QECS = {
  surface: {name:'Surface code (p = 10⁻³, 1 µs)'},
  cat:     {name:'Cat qubits, repetition code (Felis)'},
  cat_ldpc:{name:'Cat qubits, A&B 2030 LDPC spec'},
  ideal:   {name:'Ideal logical qubits (no QEC)'}
};
function physical(qec, Q, lVol, nbarMax){
  // lVol = log2(Q·D) of a coherent block; returns {d, nbar, physPerLog, tLayer, ok}
  const need = L2(EPS) - lVol;                     // log2 of max error per qubit-layer
  if(qec==='ideal') return {d:null, physPerLog:1, tLayer:10e-6, ok:true};
  if(qec==='cat_ldpc'){ const ok = lVol <= L2(EPS/1e-7); return {d:null, physPerLog:18, tLayer:10e-6, ok, pL:1e-7}; }
  if(qec==='surface'){
    for(let d=3; d<=301; d+=2){
      const lp = L2(0.1) + (d+1)/2*L2(0.1);        // 0.1·(p/p_th)^((d+1)/2), p/p_th = 0.1
      if(lp <= need) return {d, physPerLog:2*(d+1)**2*2.5, tLayer:d*1e-6, ok:true};
    }
    return {ok:false};
  }
  // cat repetition code (Gouzien et al. 2023 model as used by Felis), kappa1/kappa2 = 1e-5, kappa2 = 1e7/s
  const k = 1e-5, kap2 = 1e7, cyc = 2;             // ~2 cycles per Toffoli layer (multi-target CNOT)
  for(let d=3; d<=301; d+=2){
    for(let nb=4; nb<=nbarMax+1e-9; nb+=0.1){
      const pX = d*(d-1)*Math.exp(-2*nb), pZ = 0.056*d*(nb**0.86*k/0.013)**((d+1)/2);
      if(L2(cyc*(pX+pZ)) <= need) return {d, nbar:+nb.toFixed(1), physPerLog:(2*d-1)*1.5, tLayer:cyc*5*d/kap2, ok:true};
    }
  }
  return {ok:false};
}

// Roadmaps: logical qubits per machine (stated points), logical clock, ops per run at first FT point
const ROADMAPS = [
  {id:'ab', name:'Alice & Bob', pts:[[2028,6],[2030,200],[2032,1024],[2034,2048]], clock:10e-6, ops:[[2030,1e7]], note:'Roadmap of Nov 2026; 10 µs clock and 1e7 ops stated for 2030'},
  {id:'proq', name:'PROQCIMA (DGA/AID target)', pts:[[2030,128],[2032,1000],[2035,2048]], clock:10e-6, ops:[[2032,1e7]], note:'1,000 logical by 2032 after the May 2026 update; clock and ops assumed'},
  {id:'pasqal', name:'Pasqal', pts:[[2027,20],[2029,100],[2030,200]], clock:1e-3, ops:[[2030,1e7]], note:'2025 roadmap; 1 ms logical clock assumed (neutral atoms)'},
  {id:'quandela', name:'Quandela', pts:[[2028,50],[2030,200]], clock:10e-6, ops:[[2030,1e7]], note:'50 logical in 2028; "hundreds" in 2030 read as 200; clock assumed'},
  {id:'quobly', name:'Quobly', pts:[[2031,100]], clock:10e-6, ops:[[2031,1e7]], note:'"100 logical qubit chip" read off a 2024 slide (≈2031); clock assumed'},
  {id:'ibm', name:'IBM (reference)', pts:[[2029,200],[2033,2000]], clock:10e-6, ops:[[2029,1e8],[2033,1e9]], note:'Starling 2029, Blue Jay 2033+; clock assumed'}
];
const SCEN = {
  opt:  {name:'Optimistic', slip:0, t2:1, tOps:1, tClk:5, tCl:6},
  real: {name:'Realistic',  slip:2, t2:2, tOps:2, tClk:10, tCl:3},
  pess: {name:'Pessimistic',slip:5, t2:4, tOps:4, tClk:Infinity, tCl:2}
};
// log2 capacity of one machine in year y under scenario s
function capacity(rm, s, y){
  const pts = rm.pts.map(([yr,v])=>[yr+s.slip, v]);
  let lq;
  if(y < pts[0][0]) lq = -Infinity;
  else if(y >= pts[pts.length-1][0]) { const [y1,v1]=pts[pts.length-1]; lq = L2(v1) + (y-y1)/s.t2; }
  else { for(let i=0;i<pts.length-1;i++){ const [ya,va]=pts[i],[yb,vb]=pts[i+1]; if(y>=ya&&y<yb){ lq = L2(va)+(L2(vb)-L2(va))*(y-ya)/(yb-ya); break; } } }
  const ops = rm.ops.map(([yr,v])=>[yr+s.slip, v]);
  let lops;
  if(y < ops[0][0]) lops = -Infinity;
  else { let k=0; for(let i=0;i<ops.length;i++) if(y>=ops[i][0]) k=i; const [yo,vo]=ops[k];
         lops = L2(vo) + (k===ops.length-1 ? (y-yo)/s.tOps*L2(10) : 0); }
  const fromClk = Math.max(0, y - (pts[0][0]));
  const tLayer = rm.clock / 2**(isFinite(s.tClk) ? fromClk/s.tClk : 0);
  return {lq, lops, tLayer};
}

// Full evaluation for a year / roadmap / scenario. fleet = number of machines.
function feasibleYear(o, L, rm, s, fleet, deadline, cores){
  const lVol = L2(L.q) + L.lCoh + L2(L.depth);
  for(let y=2026; y<=2300; y++){
    const c = capacity(rm, s, y);
    if(c.lq < L2(L.q) || c.lops < lVol) continue;
    const perMachine = Math.floor(2**Math.min(c.lq - L2(L.q), 60));
    const lP = L2(fleet) + L2(perMachine);
    const lSeq = L.lW + L2(L.depth) + L2(c.tLayer);
    const lT = L.kind==='sieve' ? lSeq - Math.min(lP, L.lW - L.lCoh) : lSeq - lP/2;
    if(lT <= L2(deadline)) return {year:y, lT, lP};
  }
  return null;
}
function advantageYear(o, L, rm, s, fleet, cores){
  const cl = classical(o, cores);
  for(let y=2026; y<=2300; y++){
    const c = capacity(rm, s, y);
    const lVol = L2(L.q) + L.lCoh + L2(L.depth);
    if(c.lq < L2(L.q) || c.lops < lVol) continue;
    const lP = L2(fleet) + Math.min(c.lq - L2(L.q), 60);
    const lSeq = L.lW + L2(L.depth) + L2(c.tLayer);
    const lT = L.kind==='sieve' ? lSeq - Math.min(lP, L.lW - L.lCoh) : lSeq - lP/2;
    const lCl = cl.best - Math.max(0, y-2026)/s.tCl;
    if(lT < lCl) return {year:y, lT, lCl};
  }
  return null;
}

if(typeof module!=='undefined') module.exports = {ALGOS, TREES, CONSTS, MEMS, QECS, ROADMAPS, SCEN, logical, classical, physical, capacity, feasibleYear, advantageYear};
