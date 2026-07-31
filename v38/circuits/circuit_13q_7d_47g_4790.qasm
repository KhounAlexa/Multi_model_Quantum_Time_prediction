OPENQASM 3.0;
include "stdgates.inc";
gate sxdg _gate_q_0 {
  s _gate_q_0;
  h _gate_q_0;
  s _gate_q_0;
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
qubit[13] q;
rz(0.3348507178689187) q[1];
rx(2.1717599656681275) q[6];
z q[2];
tdg q[6];
rz(3.4567187803865966) q[8];
p(2.455556381787912) q[7];
rx(2.569461822195319) q[4];
t q[6];
ry(5.65164483258871) q[3];
rz(5.212167847667986) q[9];
rx(4.935064468394373) q[7];
sxdg q[0];
cx q[1], q[5];
tdg q[3];
tdg q[2];
t q[11];
sdg q[10];
cp(1.0598757355237367) q[3], q[8];
x q[6];
rx(0.459547139136104) q[4];
cx q[0], q[7];
h q[5];
t q[12];
csx q[11], q[5];
cz q[4], q[10];
h q[5];
U(5.865267477648486, 4.24076623535877, 0.455458081185548) q[4];
sdg q[12];
h q[3];
cx q[12], q[7];
tdg q[10];
h q[3];
h q[1];
sdg q[7];
s q[3];
t q[11];
h q[7];
h q[2];
h q[8];
p(1.192061558352052) q[9];
rx(4.979449504101905) q[7];
tdg q[8];
y q[1];
U(0.15532386945226997, 1.3983645408911802, 0.4802637660676848) q[4];
ry(5.486772466829172) q[3];
sdg q[5];
s q[6];
