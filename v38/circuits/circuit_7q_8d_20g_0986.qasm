OPENQASM 3.0;
include "stdgates.inc";
gate cs _gate_q_0, _gate_q_1 {
  t _gate_q_0;
  cx _gate_q_0, _gate_q_1;
  tdg _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  t _gate_q_1;
}
gate csx _gate_q_0, _gate_q_1 {
  h _gate_q_1;
  cs _gate_q_0, _gate_q_1;
  h _gate_q_1;
}
qubit[7] q;
p(5.800689492211259) q[2];
tdg q[3];
rx(1.6070654167616967) q[4];
p(1.8602547182379567) q[5];
tdg q[3];
s q[3];
cx q[0], q[3];
t q[6];
rz(1.6361356686496327) q[6];
p(5.826615841555524) q[1];
ry(0.8173881872389888) q[4];
x q[0];
csx q[0], q[3];
ry(2.722337499256393) q[6];
U(4.350586762553562, 3.355463713067871, 0.28935608196563944) q[0];
t q[2];
cx q[4], q[1];
p(2.3404800283493286) q[0];
tdg q[4];
h q[1];
