#version 430
uniform sampler2D rad;
uniform sampler2D plate;
uniform sampler3D noiseTex;
uniform int count;
uniform float stepB;
uniform vec3 cuts[24]; // azimuth, height, throat
uniform vec4 shape[24]; // width, height, depth, twist
out vec4 col;
const float PI=3.14159265;
float sat(float v){return clamp(v,0.,1.);}
float sq(float v){return v*v;}
float noise3(vec3 q){return textureLod(noiseTex,q/112.,0.).r;}
vec3 toFruit(vec3 w){
    float x=dot(w.xy,vec2(.976,-.218));
    float y=dot(w.xy,vec2(-.218,-.976));
    return vec3(x,.895*y+.446*w.z,.895*w.z-.446*y);
}
vec3 toWorld(vec3 f){
    float y=.895*f.y-.446*f.z;
    return vec3(.976*f.x-.218*y,-.218*f.x-.976*y,.446*f.y+.895*f.z);
}
vec3 basis(vec3 p,vec2 v,vec2 t){
    float ax=dot(p.xz,vec2(v.y,-v.x));
    return vec3(dot(vec2(ax,p.y),t),dot(vec2(p.y,-ax),t),dot(p.xz,v));
}
vec3 ibasis(vec3 p,vec2 v,vec2 t){
    float x=dot(p.xy,vec2(t.x,-t.y));
    return vec3(v.y*x+v.x*p.z,dot(p.yx,t),-v.x*x+v.y*p.z);
}
vec3 grain(vec3 p){
    return (textureLod(noiseTex,p/710.,0.).rgb*1.32+
            textureLod(noiseTex,p/327.,0.).rgb*.94+
            textureLod(noiseTex,p/151.,0.).rgb*.52);
}
vec2 V[24],T[24];vec3 C[24],S[24];
int nc;
float tooth(float x,float y,int k){
    float a=(x+.065*y+float(k)*53.)*.215;
    float e=sin(a+.6*sin(a*.43));
    return 3.3*(abs(e)-.6)+1.5*sin(1.07*a)+1.65*cos(a*.67)+1.1*cos(y*.113+a*.34);
}
float occ(vec3 f){
    float d=181.-length(f*vec3(1.,1.058,1.));
    for (int i=0;i<nc;i++){
        vec3 p=(basis(f,V[i],T[i])-C[i])/S[i];
        d=min(d,(length(p)-1.)*101.);
    }
    return smoothstep(-4.,4.,d);
}
void main(){
    vec2 xy=gl_FragCoord.xy/2.-288.;
    vec3 base=texture(plate,(xy+288.)/576.).rgb;
    float r=length(xy);
    float radius=texture(rad,vec2(atan(xy.y,xy.x)/(2.*PI),.5)).r;
    float inside=radius-r;
    float cut=float(count)-1.+stepB;
    float amt=sat(cut/10.);
    float shamt=smoothstep(1.,10.,cut);
    vec2 dp=xy-vec2(11.,138.);
    float g=exp(-.77*(sq((dp.x+.55*dp.y)/(141.-shamt*32.))+sq(dp.y/(75.-12.*shamt))));
    float h=exp(-.88*(sq((dp.x-.12*dp.y-3.)/(123.-shamt*33.))+sq((dp.y-3.)/(73.-shamt*6.))));
    vec3 table=vec3(198.5,192.,183.)+xy.x*.024+xy.y*.022;
    table-=vec3(49.,51.,52.)*g+vec3(48.,80.,74.)*h;
    table-=vec3(42.,48.,48.)*exp(-.9*(sq((dp.x-10.)/76.)+sq((dp.y-17.)/43.)));
    table+=2.1*noise3(vec3(xy*.71,5.))+1.5*noise3(vec3(xy*.11,7.));
    float bottom=smoothstep(20.,86.,xy.y);
    float shadow=bottom*smoothstep(1.,6.,cut)*(1.-smoothstep(208.,278.,r));
    float feather=1.-smoothstep(5.,18.,-inside);
    vec3 bg=mix(base,table,max(shadow,feather));
    if(inside < -16.){col=vec4(bg,0.);return;}
    float z0=179.*sqrt(max(.00001,1.-sq(r/radius)));
    float z=z0;
    vec3 ro=toFruit(vec3(xy,0.)),rd=toFruit(vec3(0,0,1));
    float bias=(xy.y*-0.031);
    z+=bias;
    vec2 hit[24];
    nc=count;
    float rim=1000.;
    for(int i=0;i<nc;i++){
        vec3 c=cuts[i];vec4 b=shape[i];
        vec2 v=vec2(sin(c.x),cos(c.x));
        vec2 t=vec2(cos(b.w),sin(b.w));
        float fac=(i==nc-1 || (i==nc-2 && (nc==5 || nc==7)))?stepB:1.;
        vec3 s=b.xyz*mix(vec3(.47,.48,.68),vec3(1.),fac);
        vec3 o=vec3(0,c.y,c.z+s.z+(1.-fac)*(187.-c.z));
        V[i]=v;T[i]=t;C[i]=o;S[i]=s;
        vec3 u=basis(rd,v,t);
        vec3 a=basis(ro,v,t)-o;
        vec3 d=u/s;
        float aa=dot(d,d);
        vec3 q=a/s;
        float zm=-dot(q,d)/aa;
        float dd=(1.-dot(q,q))/aa+zm*zm;
        if(dd < -4200.){hit[i]=vec2(800.);continue;}
        float znear=clamp(z,zm-sqrt(max(0.,dd)),zm+sqrt(max(0.,dd)));
        vec3 P=a+u*znear;
        vec3 G=grain(ro+rd*znear);
        vec3 qq=(P+G)/s;
        float w=tooth(P.x,P.y,i);
        float offset=(w*.009+dot((qq-P/s),normalize(P/s)));
        aa=dot(d,d);
        dd-=2.*offset/aa;
        float rr=sqrt(max(0.,dd));
        hit[i]=dd>0.?vec2(zm-rr,zm+rr):vec2(800.);
        rim=min(rim,(length((a+u*z)/s)-1.+offset)*117.);
    }
    int k=-1;
    for(int j=0;j<10;j++){
        int old=k;
        for(int i=0;i<nc;i++){
            if(z>=hit[i].x+.001 && z<hit[i].y){ z=hit[i].x; k=i; }
        }
        if(k==old)break;
    }
    if(k<0){
        if(inside < .5 && rim < 8. && inside > -10.) {col=vec4(bg,0.);return;}
        float shadowOut=shadow*(1.-smoothstep(-12.,-3.,inside));
        col=vec4(mix(base,table,shadowOut)*(1.-.12*(1.-smoothstep(0.,3.,rim))),float(inside>0.));
        return;
    }
    if(z < -z0+bias || inside<0.){
        col=vec4(bg,0.);return;
    }
    vec3 f=ro+rd*z;
    vec3 l=basis(f,V[k],T[k])-C[k];
    vec3 norm=normalize(ibasis(-l/(S[k]*S[k]),V[k],T[k]));
    vec3 n=normalize(toWorld(norm));
    float scrape=tooth(l.x,l.y,k);
    float striate=tooth(l.x+1.,l.y,k)-scrape;
    vec3 chip=grain(f*.63);
    vec3 micro=textureLod(noiseTex,f/133.,0.).rgb;
    vec3 n2=normalize(n+chip*.095+micro*.16+vec3(striate*.145,0.,0.));
    vec3 light=normalize(vec3(.53,-.93,.58));
    float aoc=0.;
    for(int i=0;i<18;i++){
        float a=float(i)*2.39996;
        vec3 dir=vec3(cos(a),sin(a),sin(3.65*a)*1.27);
        aoc+=occ(f+normalize(dir+norm*.66)*(21.+mod(float(i)*31.,72.)));
    }
    aoc/=18.;
    float shadowLight=.6*occ(f+toFruit(light)*52.)+.4*occ(f+toFruit(light)*102.);
    float key=max(0.,dot(n2,light));
    float distCore=length(f.xz);
    float core=1.-smoothstep(33.,75.,distCore+chip.y*3.);
    float ao=(1.-aoc*.44)*(1.-.15*shadowLight);
    float brightness=.71+key*.25+n2.z*.046+n2.x*.038-n2.y*.053+.044*f.y/157.;
    float fleck=noise3(f*.37);
    float fiber=noise3(f*vec3(.36,.075,.37));
    float rough=.019*micro.x+.017*fleck+.015*fiber-.004*scrape;
    vec3 color=mix(vec3(241.,223.,176.),vec3(220.,190.,135.),core*(.78+.19*fiber));
    color+=vec3(5.,6.,9.)*(noise3(f*.044)+.6*chip.b);
    float skin=1.-smoothstep(.5,7.,z0+bias-z+chip.x);
    color=mix(color,vec3(197.,109.,81.),.65*skin);
    color*=ao*(brightness+rough);
    color+=vec3(19.,17.,16.)*(1.-ao)+vec3(12.,4.,1.)*max(0.,-n.y*-.6);
    float wet=pow(max(0.,dot(n2,normalize(light+vec3(0.,0.,1.)))),28.);
    color+=vec3(38.,37.,36.)*(wet+.59*smoothstep(1.1,1.9,micro.g))*ao;
    // narrow, torn seed chamber and the polished pip under the flesh
    if(k==9 && f.z<46.){
        vec2 b=xy-vec2(-6.,14.);
        b=vec2(b.x-.32*b.y,b.y+.32*b.x)*1.14;
        float groove=length((b+chip.xy*1.6)/vec2(14.-b.y*.14,32.));
        float pit=length((b+chip.xy*.52)/vec2(8.2-b.y*.08,22.));
        color+=vec3(24.,17.,13.)*exp(-sq((groove-1.08)*4.));
        color=mix(color,vec3(87.,48.,26.)+vec3(11.,7.,4.)*fiber,(1.-smoothstep(.6,1.21,groove))*.93);
        color=mix(color,vec3(37.,18.,11.),1.-smoothstep(.75,1.24,pit));
        vec2 z=b-vec2(.9,-3.8);
        float u=length(z/vec2(max(2.,6.55-z.y*.14),14.2));
        vec3 pip=mix(vec3(42.,17.,10.),vec3(125.,66.,32.),sat(.45+.08*z.x-.019*z.y));
        pip+=vec3(108.,92.,72.)*exp(-sq((z.x-2.)*.5)-sq((z.y+9.)*.21));
        color=mix(color,pip,1.-smoothstep(.87,1.03,u));
    }
    col=vec4(color,1.);
}
