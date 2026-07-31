OPENQASM 3.0;
include "stdgates.inc";
gate rzz(p0) _gate_q_0, _gate_q_1 {
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
}
qubit[6] q;
rzz(5.071595592857307) q[2], q[3];
h q[3];
x q[2];
h q[1];
p(2.926424922423495) q[4];
h q[2];
s q[5];
x q[1];
