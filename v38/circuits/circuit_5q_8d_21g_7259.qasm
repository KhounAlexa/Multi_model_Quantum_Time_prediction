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
qubit[5] q;
sxdg q[2];
tdg q[0];
y q[4];
rzz(2.9671006062453658) q[2], q[0];
t q[1];
rz(2.182254531451093) q[4];
tdg q[0];
sdg q[1];
p(1.2186094787204433) q[2];
cx q[4], q[0];
rz(0.2640237828521981) q[1];
s q[4];
cx q[1], q[2];
crx(5.819904374898381) q[1], q[4];
p(5.502752764983599) q[3];
y q[1];
x q[4];
tdg q[0];
tdg q[4];
p(1.6620682426679754) q[1];
cx q[3], q[0];
