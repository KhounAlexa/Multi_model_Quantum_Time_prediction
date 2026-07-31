OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
tdg q[0];
h q[0];
p(1.2391565597729197) q[0];
h q[0];
ry(4.425162164036673) q[0];
