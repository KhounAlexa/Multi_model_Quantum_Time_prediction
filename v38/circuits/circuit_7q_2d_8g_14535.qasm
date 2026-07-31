OPENQASM 3.0;
include "stdgates.inc";
gate sxdg _gate_q_0 {
  s _gate_q_0;
  h _gate_q_0;
  s _gate_q_0;
}
qubit[7] q;
rz(4.98143205259616) q[1];
p(4.053982168990872) q[0];
tdg q[4];
p(3.839294883694371) q[2];
rz(5.688102853077452) q[2];
s q[6];
sxdg q[1];
sdg q[6];
