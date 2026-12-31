#version 430
uniform sampler2D rad;
uniform sampler3D vol,field;
out vec4 color;
float sat(float v){return clamp(v,0.,1.);}
float sq(float x){return x*x;}
float value(vec3 v){return textureLod(vol,v*.0025+.50,0.).r;}
float occ(vec3 v){
   float outside=max(length(v*vec3(.977,1.025,1.))-.5*360.,value(v)*.67);
   return 1.-smoothstep(-2.4,3.5,outside);
}
vec3 norm(vec3 p,float s){
    vec3 a=vec3(s,0,0);
    vec3 g=vec3(value(p+a)-value(p-a),value(p+a.yxy)-value(p-a.yxy),value(p+a.zyx)-value(p-a.zyx));
    return normalize(g+.0001);
}
void main(){
   vec2 xy=gl_FragCoord.xy/2.-288.;
   float r=length(xy);
   float radius=textureLod(rad,vec2(atan(xy.y,xy.x)/6.2831853,.5),0.).r;
   if(r>=radius){color=vec4(-250.,0.,0.,0.);return;}
   float z0=180.*sqrt(max(.0,1.-sq(r/radius)));
   float bias=-.025*xy.y;
   vec3 p=vec3(xy,z0+bias);
   float f=value(p);
   if(f<0.) {color=vec4(250.,0.,0.,0.);return;}
   vec3 first=p;
   for(int i=0;i<300;i++){
       float prev=p.z;
       p.z-=clamp(f*.225,.47,5.);
       if(p.z<-z0+bias) {color=vec4(-250.,0.,0.,0.);return;}
       float g=value(p);
       if(g<=0.){
           p.z=mix(p.z,prev,-g/(f-g));
           break;
       }
       f=g;
   }
   vec3 u=norm(p,1.18);
   vec3 v=norm(p,4.);
   vec3 broad=norm(p,18.);
   vec3 n=normalize(.06*u+.18*v+.76*broad);
   vec3 key=normalize(vec3(.48,-1.,.47));
   float ao=0.,shadow=0.,hi=0.;
   for(int i=0;i<48;i++){
       float j=float(i);
       float h=(j+.5)/48.;
       float angle=j*2.399963;
       vec3 d=vec3(cos(angle),sin(angle),0.);
       vec3 s=d*sqrt(1.-sq(2.*h-1.))+vec3(0.,0.,2.*h-1.);
       vec3 dir=normalize(s+n*.82);
       vec3 l=normalize(key+s*.66);
       float m=fract((j+.5)*.618034);
       ao+=(.6*occ(p+dir*(8.+m*19.))+.4*occ(p+dir*(28.+m*79.)));
       float block=max(occ(p+l*(14.+26.*m)),max(occ(p+l*(45.+47.*m)),occ(p+l*(95.+82.*m))));
       shadow+=block;
       hi+=max(.0,dot(l,n))*(1.-block);
   }
   ao/=48.;shadow/=48.;hi/=48.;
   vec3 fine=normalize(mix(n,u,.59)+.17*textureLod(field,p/162.,0.).xyz);
   float spec=pow(max(0.,dot(fine,normalize(key+vec3(0.,0.,1.)))),28.);
   float exposure=.837+.171*hi+.064*n.z+.047*n.x-.053*n.y-.115*shadow-.212*ao;
   exposure+=.026*(dot(u,key)-dot(broad,key))+.069*dot(p,vec3(-.172,-.865,.472))/171.;
   color=vec4(p.z,exposure,ao,spec*(1.-shadow));
}
