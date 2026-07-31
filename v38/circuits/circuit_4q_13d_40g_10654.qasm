OPENQASM 3.0;
include "stdgates.inc";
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
qubit[4] q;
y q[0];
rx(2.917551764658381) q[1];
x q[2];
t q[3];
cx q[0], q[1];
rzz(1.9096381996774265) q[2], q[3];
tdg q[0];
h q[1];
rz(2.262203337554903) q[2];
t q[3];
cx q[0], q[3];
cx q[1], q[2];
rx(4.507990676084469) q[0];
p(5.801780486438393) q[1];
t q[2];
h q[3];
cx q[0], q[3];
cu3(5.682867190224789, 2.139631610531973, 0.13958955992206817) q[1], q[2];
t q[0];
tdg q[1];
tdg q[2];
y q[3];
cx q[2], q[1];
rzz(5.652083728906976) q[0], q[3];
U(5.512847865689251, 3.342901878863611, 6.0745761112105825) q[0];
tdg q[1];
rz(2.182845977071512) q[2];
y q[3];
crz(2.064235309800318) q[2], q[3];
crz(6.0155271639615995) q[0], q[1];
rz(6.02843057016653) q[0];
z q[1];
ry(0.1602880224595897) q[2];
x q[3];
cx q[1], q[0];
csx q[3], q[2];
ry(4.054384819889822) q[0];
tdg q[1];
U(1.3329720320489427, 6.264040594156291, 1.7252448462606964) q[2];
p(3.26943045920462) q[3];
