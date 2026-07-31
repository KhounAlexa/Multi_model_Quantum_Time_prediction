OPENQASM 3.0;
include "stdgates.inc";
gate sxdg _gate_q_0 {
  s _gate_q_0;
  h _gate_q_0;
  s _gate_q_0;
}
qubit[2] q;
ry(4.118216716893793) q[0];
sdg q[1];
tdg q[1];
x q[0];
tdg q[0];
s q[1];
sxdg q[0];
s q[0];
sdg q[1];
