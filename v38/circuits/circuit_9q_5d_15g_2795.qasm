OPENQASM 3.0;
include "stdgates.inc";
gate rzz(p0) _gate_q_0, _gate_q_1 {
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
}
qubit[9] q;
tdg q[6];
t q[4];
sdg q[2];
rx(2.607184222485538) q[3];
tdg q[5];
rzz(4.476304775396523) q[0], q[4];
t q[3];
h q[0];
z q[3];
p(0.13726864780238957) q[1];
cx q[0], q[1];
tdg q[2];
tdg q[1];
t q[7];
t q[6];
