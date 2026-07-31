OPENQASM 3.0;
include "stdgates.inc";
gate sxdg _gate_q_0 {
  s _gate_q_0;
  h _gate_q_0;
  s _gate_q_0;
}
qubit[6] q;
p(5.936868356726882) q[2];
p(3.0006038052042703) q[4];
sxdg q[1];
sdg q[1];
tdg q[4];
