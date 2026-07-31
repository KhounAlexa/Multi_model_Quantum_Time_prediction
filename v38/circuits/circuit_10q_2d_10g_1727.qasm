OPENQASM 3.0;
include "stdgates.inc";
gate rzz(p0) _gate_q_0, _gate_q_1 {
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
}
qubit[10] q;
sx q[5];
cp(0.0462988996631605) q[3], q[5];
y q[8];
x q[6];
rx(4.4518149643602944) q[1];
tdg q[9];
p(0.725691410944121) q[0];
rzz(3.6906358247646147) q[7], q[8];
rz(4.656790346156502) q[1];
tdg q[2];
