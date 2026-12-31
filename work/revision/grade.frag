#version 430
uniform sampler2D source,lit,fruit,hold,origin;
uniform vec4 aff;
uniform vec4 palm;
uniform vec4 wrist;
uniform vec2 shift;
uniform float powerA,powerB,pulse,pa,full,t;
out vec4 final;
const vec2 res=vec2(3840.,2160.);
float sq(float x){return x*x;}
float sat(float x){return clamp(x,0.,1.);}
mat2 R(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
vec4 hal(vec2 u,float level){
    vec2 d=.54*exp2(level)/res;
    return .25*(textureLod(lit,u+d,level)+textureLod(lit,u-d,level)+textureLod(lit,u+vec2(d.x,-d.y),level)+textureLod(lit,u-vec2(d.x,-d.y),level));
}
vec3 compress(vec3 v){
    vec3 k=max(v-.76,vec3(0.));
    return min(v,vec3(.76))+.24*(1.-exp(k*(-1./.24)));
}
vec3 glow(vec3 v){return sqrt(max(vec3(0.),v));}
void main(){
    vec2 xy=gl_FragCoord.xy/1.083+vec2(235.,1.);
    vec2 st=xy+shift;
    vec2 uv=st/res;
    vec2 da=xy-vec2(1658.,670.);
    float rad=length(da);
    vec3 src=textureLod(source,uv,0.).bgr;
    float matte=1.-smoothstep(217.,280.,rad);
    float appleMask=0.;
    if(matte>.0){
        appleMask=textureLod(fruit,.5+da/576.,0.).a;
        vec3 apple=textureLod(fruit,.5+da/576.,0.).bgr;
        float same=textureLod(hold,.5+da/576.,0.).r;
        vec3 old=textureLod(origin,.5+da/576.,0.).bgr;
        vec2 corrected=vec2(dot(aff.xy,da),dot(aff.zw,da))-da;
        vec3 live=textureLod(source,uv+corrected/res,0.).bgr;
        // Keep original changing skin reflections, gain, grain and focus on the intact part.
        apple+=same*(live-old);
        src=mix(src,apple,matte);
    }
    vec2 pw=R(-wrist.z)*(st-wrist.xy)/wrist.w;
    vec2 pp=R(-pa)*(st-palm.xy)/palm.z;
    pp.y/=palm.w;
    float near=exp(-sq(rad/697.));
    vec4 emit=textureLod(lit,uv,.0);
    float hand=mix(textureLod(lit,uv,2.9).a,emit.a,.28);
    float distant=smoothstep(260.,910.,rad);
    float blur=distant*(1.-smoothstep(.00,.43,hand));
    float optical=mix(1.75,2.9,1.-smoothstep(60.,883.,xy.y));
    optical+=.36*smoothstep(1370.,2100.,xy.y);
    vec3 soft=textureLod(source,uv,optical).bgr*.5;
    vec2 di=.37*exp2(optical)/res;
    soft+=.125*(textureLod(source,uv+di,optical)+textureLod(source,uv-di,optical)+textureLod(source,uv+vec2(di.x,-di.y),optical)+textureLod(source,uv-vec2(di.x,-di.y),optical)).bgr;
    src=mix(src,soft,blur*.98);
    float lum=dot(src,vec3(.253,.655,.092));
    float bright=max(max(src.r,src.g),src.b);
    float arm=exp(-sq(pw.y/2.45)-sq(pw.x/5.2));
    float focus=max(near,max(arm*.63,exp(-sq(length(pp*vec2(.55,.34)))*.8)));
    float v=length((xy-vec2(2240.,865.))/vec2(2140.,1430.));
    float vig=clamp(1.091-.398*v*v,.40,1.);
    float room=.66+.196*focus-.097*powerA*(1.-focus*.49);
    float mObj=max(hand*.55,appleMask*.58);
    room=mix(room,.895-.019*powerA,appleMask);
    vig=mix(vig,1.,mObj*.48);
    float led=(1.-smoothstep(700.,1120.,xy.y))*(1.-smoothstep(1100.,1600.,xy.x));
    float satcolor=.69+.41*mObj-.37*led;
    vec3 c=mix(vec3(lum),src,satcolor);
    vec3 exposed=max(c*vec3(1.018,1.004,1.022)-.022,.0);
    exposed=pow(exposed,vec3(1.098,1.08,1.044))*1.07;
    float tint=1.-max(mObj,.77*appleMask);
    exposed*=mix(vec3(1.035,1.,.98),vec3(.893,.985,1.006),tint);
    exposed*=room*vig;
    exposed+=vec3(.008,.023,.032)*(1.-lum*.83);
    vec3 e=vec3(0.);
    vec3 bounce=vec3(0.);
    if(st.x>910.){
        vec4 e1=hal(uv,1.33);
        vec4 e2=hal(uv,2.65);
        vec4 e3=hal(uv,4.15);
        vec4 e4=hal(uv,5.6);
        vec4 e5=hal(uv,7.16);
        vec4 e6=hal(uv,8.53);
        float band=exp(-sq((pw.x+.56)/1.24)-sq(pw.y/1.68))*powerB;
        float palmLight=exp(-sq((length(pp)-.75)/.93))*powerA;
        float rim=sat(1.-e3.a)*hand;
        float palmEdge=1.-smoothstep(-.4,.7,pp.y);
        float spill=(.52*palmLight+.82*band);
        float green=.83+.19*pulse;
        exposed.rb*=vec2(1.)-vec2(.28,.083)*spill*hand;
        bounce+=vec3(.089,.81,.355)*spill*green*(.118+hand*(.24+rim*1.23))*(lum+.12);
        bounce+=vec3(.006,.082,.049)*exp(-sq((length(pp)-.74)/.64))*powerA*(1.-hand)*(.4+lum);
        e=.42*emit.rgb+.205*e1.rgb+.147*e2.rgb+.14*e3.rgb+.192*e4.rgb+.274*e5.rgb+.387*e6.rgb;
        e*=vec3(.55,.93,.65);
        e+=vec3(.41,.11,.31)*max(vec3(0.),e.ggg-.73);
        if(rad<400.){
            float light=smoothstep(-50.,185.,da.x)*exp(-sq((rad-142.)/121.))*(.26+appleMask*.74);
            bounce+=vec3(.013,.068,.039)*light*(.37+.63*lum)*powerA*(.74+pulse*.32);
        }
    }
    vec3 c2=compress(exposed+bounce+.071*e);
    vec3 film=glow(c2*c2+e*(.73+.23*exposed));
    film=compress(film);
    float noise=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))+t*.133));
    film+=(noise-.5)*(.009+.008*appleMask);
    final=vec4(film,1.);
}
