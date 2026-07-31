OPENQASM 3.0;
include "stdgates.inc";
gate rxx(p0) _gate_q_0, _gate_q_1 {
  h _gate_q_0;
  h _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  h _gate_q_1;
  h _gate_q_0;
}
qubit[14] q;
rxx(5.515782488118998) q[7], q[9];
t q[3];
rz(2.9688958953370146) q[4];
x q[10];
U(4.923446062203742, 0.0705228138997057, 5.18736792437689) q[8];
tdg q[5];
h q[11];
cx q[0], q[6];
cx q[6], q[12];
rz(5.692635144515925) q[0];
ry(4.634050568417562) q[8];
s q[9];
cx q[13], q[10];
p(0.9958682103894955) q[7];
t q[11];
