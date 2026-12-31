#version 430
uniform sampler2D source,clean,disk,band;
uniform sampler3D clouds;
uniform vec4 palm; // xy, radius, aspect
uniform vec4 wrist; // xy, angle, radius
uniform float weight,pa,t,spin,turn,powerA,powerB,pulse;
uniform vec2 shift;
uniform vec2 joint[21];
layout(location=0) out vec4 fx;
const float TAU=6.28318530718;
const vec2 res=vec2(3840.,2160.);
float sq(float a){return a*a;}
float sat(float x){return clamp(x,0.,1.);}
mat2 R(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
float seg(vec2 p,vec2 a,vec2 b){
    vec2 d=b-a;
    return length((p-a)-d*sat(dot(p-a,d)/dot(d,d)));
}
float hand(vec2 st,vec3 c){
    if(st.x<1920.)return 0.;
    float r=c.r-c.g;
    float chroma=c.r-c.b;
    float color=smoothstep(.046,.115,r)*smoothstep(.043,.118,chroma);
    if(color<.001)return 0.;
    if(st.x>3150.)return color*(1.-smoothstep(380.,550.,abs(st.y-wrist.y)));
    vec3 bg=textureLod(clean,(st-shift)/res,1.).bgr;
    float pad=(1.-smoothstep(820.,942.,st.y))*(1.-smoothstep(2990.,3140.,st.x));
    float delta=dot(abs(bg-c),vec3(.48,.22,.30));
    float skin=smoothstep(.145,.204,r)*.9+.1*smoothstep(.129,.176,chroma);
    float cdiff=abs(r-bg.r+bg.g)+abs(chroma-bg.r+bg.b)*.5;
    float diff=max(smoothstep(.042,.11,delta),smoothstep(.021,.058,cdiff));
    float prox=seg(st,joint[0],joint[9])-175.;
    prox=min(prox,seg(st,joint[1],joint[5])-81.);
    prox=min(prox,seg(st,joint[0],joint[2])-93.);
    prox=min(prox,seg(st,joint[1],joint[2])-88.);
    prox=min(prox,seg(st,joint[2],joint[3])-62.);
    prox=min(prox,seg(st,joint[3],joint[4])-55.);
    prox=min(prox,seg(st,joint[0],wrist.xy)-wrist.w);
    for(int i=5;i<=17;i+=4){
        prox=min(prox,seg(st,joint[i],joint[0])-73.);
        prox=min(prox,seg(st,joint[i],joint[i+1])-55.);
        prox=min(prox,seg(st,joint[i+1],joint[i+2])-49.);
        prox=min(prox,seg(st,joint[i+2],joint[i+3])-43.);
    }
    float close=1.-smoothstep(3.,49.,prox);
    float lock=1.-smoothstep(-21.,-3.,prox);
    float part=max(lock,mix(1.,max(skin,diff),pad));
    return color*close*part;
}
vec3 gas(vec2 p,float seed){return textureLod(clouds,vec3(p,t*.104+seed),0.).rgb;}
vec3 wave(vec2 v,float k){
    return gas(v*.52,k)*.62+gas(v*1.13,k)*.36+gas(v*2.5,k)*.19+gas(v*6.2,k)*.095;
}
vec3 emerald(float k){
    return mix(vec3(.012,1.,.48),vec3(.50,1.,.102),sat(k));
}
vec3 disc(vec2 st, float occ){
    vec2 p=R(-pa)*(st-palm.xy)/palm.z;
    p.y/=palm.w;
    p/=1.+p.y*.109;
    p/=mix(.67,1.,powerA);
    float r=length(p);
    if(r>1.29 || r<.23 || powerA==0.)return vec3(0.);
    float phi=atan(p.y,p.x);
    float a=.33+spin*.744+t*.106;
    vec2 v=R(-a)*p;
    vec3 w=wave(v*.194,.0);
    vec3 u=wave(R(a*.65)*p*.28,.4);
    float r1=sin(phi*5.-a*4.3+t*2.6+.36)*.5+.5;
    float r2=sin(phi*3.+a*1.7+t*.79)*.5+.5;
    float breathe=.78+.29*r2+.055*sin(t*5.)+.15*pulse;
    float field=clamp(.86+.34*w.x+.23*u.y,.17,1.56);
    float lod=1.13+.64*abs(p.x);
    float main=textureLod(disk,.5+.4296875*(v+.0025*w.yz),lod).r;
    vec2 q=R(a*.62+t*.14)*p+.003*u.xz;
    float outer=textureLod(disk,.5+.4296875*q,lod).g;
    vec2 l=R(-a*1.327-t*.12)*(p+.0105*u.xy+.004*w.zy);
    float rim=textureLod(disk,.5+.4296875*l,lod+.25).b;
    float streak=textureLod(disk,.5+.4296875*(v*1.056+.024*w.zy),lod+.5).b;
    float glint=pow(sat(.46*r1+.54*r2+.135*u.y),5.);
    float pl=exp(-sq((r-.694)/.039))+exp(-sq((r-.534)/.072));
    float flicker=.2+.65*sat(.6+w.y*.78)+.2*glint;
    vec3 f=emerald(.38+.23*w.x+.31*r1)*main*(1.44+glint*3.1+pl*.46);
    f+=emerald(.00+.27*w.z+.24*r2)*outer*1.25*(.68+.6*r1);
    f+=vec3(.08,1.,.64)*(rim*.88+streak*.48)*flicker;
    f+=vec3(.025,.81,.58)*.108*exp(-sq((r-.91+.046*u.x)/.108))*flicker;
    f+=vec3(.14,1.,.24)*pl*glint*.21;
    float arc=mod(phi-a+TAU+.392699,.785398)-.392699;
    vec2 point=vec2(r-.692,arc*.69);
    vec2 d=R(phi)*point;
    float star=exp(-dot(point,point)*2100.)+.67*exp(-sq(d.x/.126)-sq(d.y/.006));
    f+=vec3(.68,1.,.34)*star*(.18+2.4*glint);
    return f*field*breathe*powerA*(1.-.986*occ);
}
float arcInk(vec2 p,float rot,float ratio,float rad,float off,float amt){
    vec2 v=vec2(p.y,(p.x-off)/ratio)/rad;
    float r=length(v);
    if(r>1.164 || r<.38)return 0.;
    vec2 q=R(rot)*v;
    vec3 g=wave(.168*q,.34);
    vec3 a=textureLod(disk,.5+.4296875*(q+.014*g.xy),1.97).rgb;
    return (a.b*1.27+a.g*.29+a.r*amt)*sat(.61+.38*g.z);
}
vec3 cuff(vec2 st,float occ){
    float rad=wrist.w;
    vec2 p=R(-wrist.z)*(st-wrist.xy)/rad;
    if(length(p)>3.3 || powerB<=0.)return vec3(0.);
    float ratio=.48+.082*turn;
    float a=spin*.72-t*.32;
    vec3 w=wave(p*.101,.5);
    float y=clamp(p.y/1.24,-1.,1.);
    float depth=sqrt(max(0.,1.-y*y));
    float phi=asin(y);
    float phib=3.14159265-phi;
    vec3 f=vec3(0.);
    float inten=0.;
    for(int j=0;j<2;j++){
        bool front=j==0;
        float dir=front?1.:-1.;
        float x=(p.x+.17+dir*depth*ratio*1.24);
        float u=x/.55+.5;
        if(u>=0. && u<1. && abs(p.y)<=1.24){
            float ang=front?phi:phib;
            float ink=textureLod(band,vec2((ang+a)*.15915494,u)+.0017*w.xy,2.23+.94*abs(y)).r;
            float beam=.67+.33*sin(ang*5.+a*6.+t*1.73);
            float flick=clamp(.82+.24*w.x+.28*beam,.25,1.58);
            vec3 core=emerald(.72+.22*w.y+.20*beam)*ink*(1.28+beam*.95)*flick;
            core+=vec3(.09,1.,.28)*.121*beam*exp(-sq(x/.30));
            f+=core*(front?1.:.78*(1.-occ));
        }
    }
    float l=arcInk(p,a*1.14,ratio,1.54,-.25,.0);
    float m=arcInk(p,-a*.72,ratio+.04,2.11,.69,.28);
    float h=arcInk(p,a*.81+t*.21,ratio,2.32,1.12,.0);
    float d=length(vec2(p.y,(p.x-.82)/ratio));
    float ff=.57+.43*sin(atan(p.y,p.x)*3.+a*2.+w.z);
    f+=emerald(.42+.3*w.y)*l*.88*(1.-smoothstep(-.39,-.14,p.x)*occ);
    f+=vec3(.059,.98,.64)*(m*1.43+h*.77)*(.78+.22*ff)*(1.-smoothstep(.56,.91,p.x)*occ);
    f+=vec3(.054,.92,.63)*.15*ff*exp(-sq((d-1.98+.16*w.x)/.24))*(1.-smoothstep(.36,.75,p.x)*occ);
    return f*powerB*(.94+.16*pulse);
}
void main(){
    vec2 st=gl_FragCoord.xy;
    if(st.x<1710.){fx=vec4(0.);return;}
    vec3 c=textureLod(source,st/res,1.3).bgr;
    float occ=hand(st,c);
    fx=weight*vec4(disc(st,occ)+cuff(st,occ),occ);
}
