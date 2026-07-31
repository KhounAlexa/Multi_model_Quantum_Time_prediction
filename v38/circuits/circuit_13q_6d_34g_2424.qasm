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
qubit[13] q;
p(0.5027877996831148) q[6];
tdg q[10];
cx q[2], q[1];
ry(0.849848267869581) q[9];
ry(0.9035056000360485) q[11];
s q[11];
sdg q[5];
sdg q[12];
h q[2];
cx q[4], q[6];
rx(3.7621789057432857) q[2];
x q[11];
sxdg q[8];
rzz(5.388037548559583) q[6], q[0];
cx q[10], q[9];
t q[3];
tdg q[3];
h q[2];
h q[4];
rz(0.2109738250419664) q[7];
ry(4.443592103978592) q[12];
p(2.8282704353906243) q[11];
y q[8];
t q[10];
tdg q[7];
rx(1.5948427631271431) q[10];
t q[11];
cz q[4], q[7];
t q[12];
tdg q[10];
U(0.07273340640401722, 1.2838744597222846, 4.919752534868371) q[11];
tdg q[9];
x q[12];
sx q[10];
