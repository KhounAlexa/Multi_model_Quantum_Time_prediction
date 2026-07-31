OPENQASM 3.0;
include "stdgates.inc";
gate sxdg _gate_q_0 {
  s _gate_q_0;
  h _gate_q_0;
  s _gate_q_0;
}
qubit[15] q;
cz q[3], q[14];
sdg q[13];
p(1.9558248902858435) q[0];
tdg q[14];
sx q[2];
tdg q[1];
h q[10];
p(2.269144245287556) q[13];
rz(2.6146451433882607) q[6];
t q[3];
s q[2];
cx q[14], q[8];
rz(5.949178907042827) q[11];
p(5.332447008055731) q[0];
sxdg q[2];
s q[6];
rz(3.712021950853179) q[4];
