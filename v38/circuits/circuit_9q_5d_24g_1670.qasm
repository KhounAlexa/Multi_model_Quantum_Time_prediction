OPENQASM 3.0;
include "stdgates.inc";
gate sxdg _gate_q_0 {
  s _gate_q_0;
  h _gate_q_0;
  s _gate_q_0;
}
gate rzz(p0) _gate_q_0, _gate_q_1 {
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
}
qubit[9] q;
x q[8];
rz(0.5991631756997401) q[0];
swap q[1], q[6];
sxdg q[7];
rz(2.2805959690680213) q[0];
t q[7];
h q[1];
p(4.373058787558248) q[2];
x q[6];
z q[7];
z q[4];
rz(3.041453368409621) q[8];
tdg q[3];
h q[3];
t q[1];
U(0.32917352421560725, 1.933243300387853, 3.4687866095542454) q[5];
t q[7];
h q[0];
cx q[2], q[8];
rx(5.607066497587323) q[6];
ry(4.34228529460031) q[8];
rzz(1.2614075055654936) q[0], q[2];
tdg q[0];
rx(1.2324393783959824) q[5];
