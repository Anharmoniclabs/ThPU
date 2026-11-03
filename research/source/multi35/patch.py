def patched_audit(s):
    import hashlib
    if hashlib.sha256(s.encode()).hexdigest() != "e69a59d963fa56072e8589a2d1c26666168f867eaf2547526b2ab34ee5480a1a":
        raise ValueError("Unexpected 35B source version")
    for old, new in [
        ("coverage[3][40]", "coverage[8][40]"), ("step < 3;", "step < 8;"), ("j<3;++j", "j<8;++j"),
        ("static int step;", "static int step, width;"),
        ("mode=argv[1][0];", '''mode=argv[1][0];
        const char *msg=std::getenv("THPU_PROMPT"), *w=std::getenv("THPU_SCALE_WIDTH");
        if (!msg || !*msg || !w || (strcmp(w,"2") && strcmp(w,"128"))) return 31;
        width=std::atoi(w); std::fprintf(stderr,"SCALE_WIDTH %d\\n",width);'''),
        ('"Reply briefly: what is two plus two?"', 'msg'),
        ("char piece[1024];", 'fprintf(stderr,"EOG %d\\n",int(llama_vocab_is_eog(vocab,token))); char piece[1024];'),
        ("double max_pair = 0;\n    for (int i=0; i<dim; i+=2)", """double scales[64];
        for(int start=0;start<dim;start+=width) {
        double max_pair=0;
        for(int i=start;i<start+width;i+=2)"""),
        ("const double scale = max_pair", "scales[start/width] = max_pair"),
        ("    for (int i=0; i<dim; i+=2) {\n        const int16_t lo=q15", """    }
        for (int i=0;i<dim;i+=2) {
            const double scale=scales[i/width];
            const int16_t lo=q15"""),
        ("(scale/32768.)", "(scales[i/width]/32768.)"),
    ]:
        if s.count(old)!=1: raise ValueError("35B source patch mismatch: "+old)
        s=s.replace(old,new)
    return s
