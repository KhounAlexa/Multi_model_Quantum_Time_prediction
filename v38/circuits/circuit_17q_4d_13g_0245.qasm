OPENQASM 3.0;
include "stdgates.inc";
gate rzz(p0) _gate_q_0, _gate_q_1 {
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
}
qubit[17] q;
cx q[15], q[12];
y q[7];
p(1.2644521509841147) q[15];
t q[12];
h q[14];
tdg q[9];
rzz(2.833734636207497) q[6], q[7];
z q[12];
tdg q[10];
tdg q[1];
y q[12];
s q[5];
ry(5.5235285720358664) q[15];
