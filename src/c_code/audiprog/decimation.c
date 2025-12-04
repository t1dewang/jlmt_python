/* decimation.c */

/*------------------------------------------------------------------------------
    IPEM Toolbox - Toolbox for perception-based music analysis 
    Copyright (C) 2005 Ghent University 
    
    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.
    
    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.
    
    You should have received a copy of the GNU General Public License
    along with this program; if not, write to the Free Software
    Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA
------------------------------------------------------------------------------*/
/* decimation.c */
/* Modernized for Cross-Platform Compatibility */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#include "audiprog.h"
#include "decimation.h"
#include "../library/command.h" /* 为了使用 open_writefile 等函数 */

#define  order    3        /* order of decimation filter at 2fssig    */
#define  nh       8        /* 2.nh+1 = length of decimation filter h  */
#define  nh2   2*nh
#define  ndel 14*nh        /* maximum length required for delay lines */
#define  fres     4.00     /* resonance frequency of OMEF (in kHz)    */
#define  Ares     2.25     /* amplitude at resonance frequency        */
#define  fhp      0.25     /* cut-off frequency of high-pass section  */

#ifndef pi
#define pi 3.14159265358979323846
#endif

typedef double state_array[ndel-1+1];

typedef struct{
               double a1,a2; /* coefficients of numerator              */
               double b1,b2; /* coefficients of denominator            */
               double w1,w2; /* cell's state variables                 */
              } celldata;

typedef struct{
               double   gain;
               celldata cell[order+1];
              } lpfdata;

static double  zhp;             /* pole of HPF in OMEF                     */
static double  gain;            /* gain-factor in OMEF                     */
static double  b1,b2;           /* denominator coefficients of OMEF        */
static double  xhp,yhp;         /* state variables of HPF in OMEF          */
static double  yn1,yn2;         /* state variables of OMEF                 */

static double  h[nh2+1];        /* h of decimation filters: h[0]..h[2.nh]  */
static state_array d0,d1,d2,d3; /* state vectors of the decimation filters */

// [修改] long -> int32_t
static int32_t ptrin[4+1];      /* ptrin[j] points to where to add input   */
static int32_t Td[4+1];         /* Td[j] : delay with respect to input     */

static lpfdata  DF0;            /* special decimation filter DF0           */


double h2_omef(double f)
{
 double rz,iz,rz2,iz2,y;

 rz =cos(2*pi*f/fssig); iz =sin(2*pi*f/fssig);
 rz2=cos(4*pi*f/fssig); iz2=sin(4*pi*f/fssig);
 y=(pow(rz-1.0,2.0)+pow(iz,2.0))/(pow(rz-zhp,2.0)+pow(iz,2.0));
 return y/(pow(rz2+b1*rz+b2,2.0)+pow(iz2+b1*iz,2.0));
}

void write_omef(void)
{
 int32_t i;
 double f,y,ydb;

 if (open_writefile("omef.dat")) 
 {for (i=1;i<=100;i++)
  {f=i*fssig/200.0; y=gain*sqrt(h2_omef(f)+1.0E-06); ydb=8.68*log(y);
   fprintf(writefile,"%7.3f%8.4f%7.2f\n",f,y,ydb);
  }
  close_writefile();
 }
}

double h_decim(double f,double fs)
{
 int32_t m;
 double y;

 y=h[nh]; for (m=1;m<=nh;m++) y=y+2*h[nh-m]*cos(2*pi*m*f/fs);
 return y;
}

void write_decim(void)
{
 int32_t i;
 double f,y,ydb;

 if (open_writefile("decim.dat"))
 {for (i=1;i<=100;i++)
  {f=i*fssig/200.0; y=h_decim(f,fssig); ydb=8.68*log(y);
   fprintf(writefile,"%7.3f%8.4f%7.2f\n",f,y,ydb);
  }
  close_writefile();
 }
}

void setup_omef(void)
{
 double alpha,theta,rx;

 rx=1.0-1.0/Ares; theta=2*pi*fres/fssig;
 b2=pow(rx,2.0); b1=-2*rx*cos(theta); zhp=1;
 do
 {alpha=sqrt(h2_omef(fres))*(1+b1+b2)/Ares;
  rx=1.0-sqrt(alpha)*(1.0-rx); b2=pow(rx,2.0); b1=-2*rx*cos(theta);
 }
 while (fabs(alpha-1.0)>=0.05);
 zhp=1.0-2*pi*fhp/fssig; gain=1+b1+b2;
 write_omef();
}

void init_omef(void)
{
 xhp=0; yhp=0; yn1=0; yn2=0;
}

double omef(double xn)
{
 double yn;

 yhp=zhp*yhp+xn-xhp; xhp=xn;
 yn=gain*yhp-b1*yn1-b2*yn2; yn2=yn1; yn1=yn;
 return yn;
}

void design_DF0(void)
{
 DF0.gain=0.04435;
 DF0.cell[1].a1=0.35876;  DF0.cell[1].a2=1; 
 DF0.cell[1].b1=-0.20127; DF0.cell[1].b2=0.86735;
 DF0.cell[2].a1=0.79104;  DF0.cell[2].a2=1; 
 DF0.cell[2].b1=-0.36732; DF0.cell[2].b2=0.54560;
 DF0.cell[3].a1=1.74419;  DF0.cell[3].a2=1; 
 DF0.cell[3].b1=-0.61855; DF0.cell[3].b2=0.18040;
}

void setup_decimation(void)
{
 int32_t m;

 h[0]= 0.30106236E-02;
 h[1]= 0.16853167E-01;
 h[2]= 0.21166865E-01;
 h[3]=-0.95273824E-02;
 h[4]=-0.57905637E-01;
 h[5]=-0.42390779E-01;
 h[6]= 0.96695431E-01;
 h[7]= 0.29275990E+00;
 h[8]= 0.38665709E+00;

 for (m=1;m<=nh;m++) h[nh+m]=h[nh-m];

 if (ndecim<3) {Td[0]=6*nh-8;  Td[1]=3*nh; Td[2]=nh;   Td[3]=0;}
          else {Td[0]=14*nh-8; Td[1]=7*nh; Td[2]=3*nh; Td[3]=nh;}
       
 Tdecim=Td[1]/fssig;
 write_decim();
 if (fsmp!=fssig) {design_DF0();}
}

void init_decimation(void)
{
 int32_t m;

 for (m=1;m<=order;m++) {DF0.cell[m].w1=0; DF0.cell[m].w2=0;}
 ptrin[0]=0; for (m=0;m<=ndel-1;m++) d0[m]=0;

 ptrin[1]=0; for (m=0;m<=ndel-1;m++) d1[m]=0;
 ptrin[2]=0; for (m=0;m<=ndel-1;m++) d2[m]=0;
 ptrin[3]=0; for (m=0;m<=ndel-1;m++) d3[m]=0;
 n=0;
}

// [修改] long j -> int32_t j
void decimation(int32_t j, double *xn, state_array d)
{
 int32_t nd,m; 

 nd=ptrin[j]-1; if (nd<0) nd=nd+ndel; ptrin[j]=nd;
 d[nd]=*xn;
 *xn=h[0]*(*xn);
 for (m=1;m<=nh2;m++) {nd++; if (nd==ndel) nd=0; *xn=*xn+h[m]*(d[nd]);}
}

void decimate(double xn)
{
 int32_t t,m;
 double x,yn;

 if (fsmp==fssig) t=n+n; 
 else 
 {t=n; yn=DF0.gain*xn;
  for (m=1;m<=order;m++) 
  {x=yn-DF0.cell[m].b1*DF0.cell[m].w1-DF0.cell[m].b2*DF0.cell[m].w2; 
   yn=x+DF0.cell[m].a1*DF0.cell[m].w1+DF0.cell[m].a2*DF0.cell[m].w2; 
   DF0.cell[m].w2=DF0.cell[m].w1; DF0.cell[m].w1=x;
  }
  m=ptrin[0]-1; if (m<0) m=m+ndel; ptrin[0]=m; d0[m]=2*yn;
  m=m+Td[0]; if (m>=ndel) m=m-ndel; decim[1]=d0[m];
 }
 if (t % 2==0) 
 {decimation(1,&xn,d1);
  m=ptrin[1]+Td[1]; if (m>=ndel) m=m-ndel;
  decim[2]=d1[m];
  if (t % 4==0)
  {decimation(2,&xn,d2);
   m=ptrin[2]+Td[2]; if (m>=ndel) m=m-ndel;
   decim[3]=d2[m];
   if (t % 8==0)
     if (ndecim<3) decim[4]=xn;
     else
     {decimation(3,&xn,d3);
      m=ptrin[3]+Td[3]; if (m>=ndel) m=m-ndel;
      decim[4]=d3[m]; if (t % 16==0) decim[5]=xn;
     }
  }
 }
}