OPENQASM 3.0;
include "stdgates.inc";
gate cu3(p0, p1, p2) _gate_q_0, _gate_q_1 {
  p(0.5*p1 + 0.5*p2) _gate_q_0;
  p((-0.5)*p1 + 0.5*p2) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  U((-0.5)*p0, 0, (-0.5)*p1 - 0.5*p2) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  U(0.5*p0, p1, 0) _gate_q_1;
}
gate rzz(p0) _gate_q_0, _gate_q_1 {
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
}
qubit[2] q;
p(2.8540214310342336) q[0];
s q[1];
cx q[1], q[0];
rx(6.19415866584636) q[0];
p(2.5140441342322406) q[1];
swap q[1], q[0];
t q[0];
s q[1];
cu3(0.23414203741712084, 5.598407884067463, 2.0567671674730064) q[0], q[1];
t q[0];
tdg q[1];
rzz(0.21733611646359074) q[0], q[1];
