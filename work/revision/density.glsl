#version 430
layout(local_size_x=8,local_size_y=8,local_size_z=4)in;
layout(r16f,binding=0) uniform writeonly image3D volume;
uniform sampler3D field;
uniform vec4 dir[16]; // sin, cos, roll sin, roll cos
uniform vec4 size[16]; // center height, radius at deepest point, halfwidth, halfheight
uniform int n,prev;
uniform float progress;
uniform vec4 taper[16];
float sq(float x){return x*x;}
vec3 noisev(vec3 x){return textureLod(field,x/96.,0.).rgb;}
float grove(float u,float v,float i){
    float a=(u+v*.071+31.7*i)*.166;
    a+=.45*sin(a*.532+i)+.23*sin(.92*a+1.);
    float edge=abs(sin(a*.5));
    return 6.23*exp(-sq(edge*3.8))-1.76*edge+2.32*sin(a*.584)+1.32*sin(a*1.53+v*.071);
}
void main(){
    ivec3 idx=ivec3(gl_GlobalInvocationID.xyz);
    vec3 w=vec3(idx)+.5-200.;
    if(dot(w,w)>195.*195.){imageStore(volume,idx,vec4(40.));return;}
    // camera coordinates to apple axis
    float x=dot(w.xy,vec2(.981,-.194));
    float h=dot(w.xy,vec2(-.194,-.981));
    vec3 p=vec3(x,.877*h+.480*w.z,.877*w.z-.480*h);
    vec3 b=noisev(p/26.2),c=noisev(p/9.8),m=noisev(p/4.3),f=noisev(p/2.1);
    vec3 tear=3.92*b+1.65*c+.80*m+.53*f+.34*noisev(p*.87);
    vec3 q=p+tear;
    float sdf=-260.;
    for (int i=0;i<n;i++){
        vec4 a=dir[i];
        vec4 s=size[i];
        vec4 profile=taper[i];
        float v=dot(q.xz,a.xy);
        if(v<s.y-24.)continue;
        float lateral=dot(q.xz,vec2(a.y,-a.x));
        float vertical=q.y-s.x;
        float X=lateral*a.w+vertical*a.z;
        float Y=vertical*a.w-lateral*a.z;
        X+=profile.z*(v-92.)+.027*Y;
        Y+=profile.w*(v-92.);
        float width=s.z;
        float height=s.w;
        float root=s.y+grove(X,Y,float(i))*.86;
        float z=clamp((v-s.y)/112.,0.,1.45);
        float upper=Y>0.?1.0+profile.x:1.-profile.x;
        float x1=abs(X)/(width*(1.+.09*z));
        float y1=abs(Y)/(height*upper*(1.+.035*z));
        float bite=pow(x1,2.32)+pow(y1,2.50);
        float d=(1.-bite)*105.;
        float center=v-root;
        float bevel=center-(sq(x1)*53.+sq(y1)*25.+abs(y1)*25.+
                       pow(abs(x1),5.)*35.+pow(abs(y1),5.)*47.);
        float ridge=2.6*sin(X*.08+i*5.3)+b.x*3.+2.*c.y;
        float value=min(d+ridge,bevel+ridge+profile.y*Y);
        if(i>=prev){
            // Opening a fracture along the outside of the fruit, followed by the chunk separating.
            float leading=clamp((v-37.+.22*X+.09*Y)/141.,0.,1.);
            float stress=(1.-progress);
            float rake=clamp(.52+Y/224.,0.,1.);
            float line=pow(stress,1.28)*(1.2-.56*leading+.175*rake);
            value-=111.*line;
        }
        sdf=max(sdf,value);
    }
    imageStore(volume,idx,vec4(sdf));
}
