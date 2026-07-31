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
gate cu3(p0, p1, p2) _gate_q_0, _gate_q_1 {
  p(0.5*p1 + 0.5*p2) _gate_q_0;
  p((-0.5)*p1 + 0.5*p2) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  U((-0.5)*p0, 0, (-0.5)*p1 - 0.5*p2) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  U(0.5*p0, p1, 0) _gate_q_1;
}
qubit[11] q;
cx q[7], q[10];
cx q[1], q[4];
ry(5.7442199075597475) q[3];
sxdg q[0];
rz(2.49796899822066) q[7];
sdg q[4];
p(4.321776493312899) q[9];
t q[1];
h q[10];
s q[2];
h q[10];
cx q[4], q[7];
rzz(3.0000459388231158) q[9], q[0];
z q[10];
rx(2.3760177856611127) q[2];
p(1.051519645182081) q[1];
cp(1.9189111786380089) q[5], q[3];
x q[0];
tdg q[8];
h q[10];
tdg q[9];
rz(0.41586095576113963) q[2];
tdg q[9];
cu3(3.353242449038742, 0.6533083625936629, 5.906599881644837) q[0], q[10];
x q[5];
rz(0.1365512137204011) q[9];
rz(5.478417292923756) q[8];
cx q[6], q[0];
h q[1];
