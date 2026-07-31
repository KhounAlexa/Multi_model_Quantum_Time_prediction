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
qubit[9] q;
tdg q[4];
p(0.5400000769919118) q[3];
ry(2.531156679981896) q[4];
rz(5.689289894385848) q[0];
cx q[5], q[4];
tdg q[8];
tdg q[6];
p(3.174002151923167) q[4];
tdg q[2];
x q[7];
tdg q[0];
rx(5.222092509650625) q[5];
x q[4];
p(3.8335661644971917) q[8];
rz(5.264531608372997) q[5];
x q[5];
rz(4.343738736520079) q[8];
csx q[2], q[5];
cp(2.2223537281806904) q[3], q[7];
cx q[5], q[7];
p(4.5998535399080085) q[7];
x q[5];
rz(3.195897285732397) q[8];
p(5.65255847809322) q[2];
