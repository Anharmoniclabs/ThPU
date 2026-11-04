// Grok pairs the first and second halves of each head (NeoX layout).
// Reordering performs no arithmetic; every significand product goes through QMUL.
static void grok_rotate(LimbEngine &engine,float *row,const float *trig,int dim,unsigned tile) {
    std::vector<float> pairs(dim);
    for (int i=0;i<dim/2;++i) { pairs[2*i]=row[i]; pairs[2*i+1]=row[i+dim/2]; }
    engine.rotate(pairs.data(),trig,dim,tile);
    for (int i=0;i<dim/2;++i) { row[i]=pairs[2*i]; row[i+dim/2]=pairs[2*i+1]; }
}
