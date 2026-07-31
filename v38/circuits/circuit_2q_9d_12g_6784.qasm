OPENQASM 3.0;
include "stdgates.inc";
gate sxdg _gate_q_0 {
  s _gate_q_0;
  h _gate_q_0;
  s _gate_q_0;
}
qubit[2] q;
ry(1.4789544905676753) q[1];
t q[1];
sxdg q[1];
y q[1];
x q[1];
tdg q[1];
rx(4.084625177426607) q[1];
ry(5.3333006871951465) q[1];
tdg q[0];
h q[1];
U(0.5625673958462665, 0.5417784738934586, 6.025676120528995) q[0];
tdg q[0];
