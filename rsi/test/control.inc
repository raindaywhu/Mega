// Known-good CPU control for validating the judge. Not a device-validated implementation.
for (unsigned l=0; l<40; ++l) {
    const int32_t k = meta[2*l], j = meta[2*l+1];
    if (role==0) {
        for (unsigned r=block; r<active; r+=grid) {
            int32_t p = l ? out[(3*l-1)*64+r] : in[r];
            int32_t v = k<0 ? 0 : (k==static_cast<int>(l)
                ? (p*3+17+l+(l==20 ? delta : 0))%32749 : out[(3*k)*64+r]);
            put(out,l,role,r,v);
        }
    }
    meet();
    if (role==1) {
        for (unsigned r=block; r<active; r+=grid) {
            int32_t p = l ? out[(3*l-1)*64+r] : in[r];
            int32_t v = j<0 ? 0 : (j==static_cast<int>(l)
                ? (p*5+out[3*l*64+r]+l+11)%32749 : out[(3*j+1)*64+r]);
            put(out,l,role,r,v);
        }
    }
    meet();
    if (role==2) {
        for (unsigned r=block; r<active; r+=grid) {
            int32_t p = l ? out[(3*l-1)*64+r] : in[r];
            put(out,l,role,r,(p*7+3*out[3*l*64+r]+out[(3*l+1)*64+r]+l+1)%32749);
        }
    }
    meet();
}
