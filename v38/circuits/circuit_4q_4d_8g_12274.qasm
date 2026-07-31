OPENQASM 3.0;
include "stdgates.inc";
gate sxdg _gate_q_0 {
  s _gate_q_0;
  h _gate_q_0;
  s _gate_q_0;
}
qubit[4] q;
tdg q[3];
ry(6.138850641039106) q[1];
y q[0];
ry(1.180632472758003) q[3];
z q[0];
U(5.516602059549739, 1.7166999212316265, 5.66214425507205) q[3];
p(4.794183104501456) q[3];
sxdg q[2];
