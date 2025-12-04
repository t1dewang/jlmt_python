/* hcmbank.c */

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
/* hcmbank.c */
/* Modernized for Cross-Platform Compatibility */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#include "audiprog.h"
#include "hcmbank.h"
#include "../library/command.h" /* 为了使用 open_writefile */

#ifndef pi
#define pi 3.14159265358979323846
#endif

#define  tau1      8.0       /* smallest time constant (ms) of LPF     */
#define  tau2     40.0       /* largest time constant (ms) of LPF      */
#define  ratio     0.860     /* mixing ratio in LPF                    */
#define  fsat      0.150     /* saturation firing rate (/ms)           */
#define  yref      0.001     /* value added to the input sample        */
#define  fe        1.250     /* cutoff frequency of EEF                */

typedef struct{
               double a1q,a2q;   /* coefficients of the AGC          */
               double g1q,c1,c2; /* lowpass filter section           */
               double zn;        /* state variable of cell 1 of LPF  */
               double w1n,fn;    /* state variables of cell 1 of LPF */
               double w2n,qn;    /* state variables of cell 2 of LPF */
               double qfac;      /* precomputed fsat/(bias+sqrt(qn)) */
              } hcmdata;

typedef struct{
               double b;       /* - envelope extraction LPF --------  */
               double b1,b2;   /* coefficients                        */
               double g1,g2;   /* gain factors                        */
               double y1n;     /* output of first order cell          */
               double wn1,wn2; /* state vector of 2nd order cell      */
              } eefdata;

static double   bias;               /* bias in gain control branch         */
static double   factor2;            /* fsat/sqr(bias)                      */
static hcmdata  hcmd[max_nchan+1];  /* coefficients + state vars of hcm's  */
static eefdata  eefd[max_nchan+1];  /* coefficients + state vars of eef's  */

static FILE* sEnvelopeFile = NULL; 

/* Open the firing probability envelope file.
   Returns 1 on success, 0 on failure */
int32_t HCMBank_OpenEnvelopeFile(const char* inFileNameWithPath)
{
	if (sEnvelopeFile != NULL) fclose(sEnvelopeFile); // 防止重复打开未关闭
	sEnvelopeFile = fopen(inFileNameWithPath,"wb");
	return (sEnvelopeFile == NULL) ? 0 : 1;
}

/* Close the firing probability envelope file. */
void HCMBank_CloseEnvelopeFile(void)
{
	if (sEnvelopeFile != NULL) {
		fclose(sEnvelopeFile);
		sEnvelopeFile = NULL;
	}
}

/* Finalize HCM bank */
void finish_hcmbank(void)
{
	HCMBank_CloseEnvelopeFile();
}

double h_eef(int32_t p, double f, double fs)
{
 double rz,iz,rz2,iz2,x,y;

 rz =cos(2*pi*f/fs); iz =sin(2*pi*f/fs);
 rz2=cos(4*pi*f/fs); iz2=sin(4*pi*f/fs);
 x=pow(rz+1.0,2.0)+pow(iz,2.0); 
 y=x/(pow(rz-eefd[p].b,2.0)+pow(iz,2.0));
 
 return eefd[p].g1*eefd[p].g2*x*sqrt(y/(pow(rz2+eefd[p].b1*rz+eefd[p].b2,2.0)
        +pow(iz2+eefd[p].b1*iz,2.0)));
}

void write_eef(void)
{
 int32_t i,p;
 int32_t prev_s; // [修复] long -> int32_t
 double f,fs,y,ydb;

 if (open_writefile("eef.dat")) 
 {for (i=1;i<=100;i++)
  {f=i*fsmp/1600.0; fprintf(writefile,"%7.3f",f); prev_s=0;
   for (p=1;p<=nchan;p++) if (step[p]!=prev_s)
   {fs=fsmp/step[p]; prev_s=step[p];
    y=h_eef(p,f,fs); ydb=8.68*log(y+1.0E-04);
    fprintf(writefile,"%7.2f",ydb);
   }
   fprintf(writefile,"\n");
  }
  close_writefile();
 }
}

double h_lpf(int32_t p, double f, double fs)
{
 double rz,iz,x,y;

 rz=cos(2*pi*f/fs); iz=sin(2*pi*f/fs);
 y=1.0/(pow(rz-hcmd[p].c1,2.0)+pow(iz,2.0));
 x=pow(hcmd[p].a1q*rz-hcmd[p].a2q,2.0)+pow(hcmd[p].a1q*iz,2.0); 
 y=y*x/(pow(rz-hcmd[p].c2,2.0)+pow(iz,2.0));
 return hcmd[p].g1q*sqrt(y);
}

void write_lpf(void)
{
 int32_t i,p;
 int32_t prev_s; // [修复] long -> int32_t
 double f,fs,y,ydb;

 if (open_writefile("lpf.dat")) 
 {for (i=1;i<=100;i++)
  {f=i/200.0; fprintf(writefile,"%7.3f",f); prev_s=0;
   for (p=1;p<=nchan;p++) if (step[p]!=prev_s) 
   {fs=fsmp/step[p]; prev_s=step[p];
    y=h_lpf(p,f,fs); ydb=8.68*log(y+1.0E-04);
    fprintf(writefile,"%7.2f",ydb);
   }
   fprintf(writefile,"\n");
  }
  close_writefile();
 }
}


void setup_hcmbank(void)
{
 int32_t p;
 double fsp,kb,tau;
 double tmp1;

 Tmodel+=0.9/(2*pi*fe); 
 for (p=1;p<=nchan;p++)
 {fsp=fsmp/step[p]; 
  hcmd[p].c1=(2*fsp*tau1-1.0)/(2*fsp*tau1+1.0); 
  hcmd[p].g1q=0.5*(1.0-hcmd[p].c1);
  hcmd[p].c2=(2*fsp*tau2-1.0)/(2*fsp*tau2+1.0); tau=ratio*tau1+(1.0-ratio)*tau2;
  hcmd[p].a1q=(1.0-hcmd[p].c2)*(0.5+fsp*tau1*tau2/tau);
  hcmd[p].a2q=(2*fsp*tau1*tau2-tau)*hcmd[p].a1q/(2*fsp*tau1*tau2+tau);

  kb=pi*fe/fsp; kb=cos(kb)/sin(kb);
  eefd[p].b=(kb-1.0)/(kb+1.0); eefd[p].g1=0.5*(1.0-eefd[p].b);
          
  tmp1=pow(kb,2.0);
  eefd[p].b2=(1.0+tmp1-kb)/(1.0+tmp1+kb);
  eefd[p].b1= 2.0*(1.0-tmp1)/(1.0+tmp1+kb);
  eefd[p].g2=0.25*(1.0+eefd[p].b1+eefd[p].b2);
 }
 bias=sqrt(yref*fsat/fspont)-sqrt(yref); factor2=fsat/pow(bias,2.0);
 write_lpf(); write_eef();
}


/* Initialize HCM bank */
void init_hcmbank(const char* inOutputFileName)
{
 int32_t p;

 for (p=1;p<=nchan;p++)
 {hcmd[p].zn=yref; hcmd[p].qn=yref; hcmd[p].qfac=0; 
  hcmd[p].w1n=yref; hcmd[p].w2n=yref/(hcmd[p].a1q-hcmd[p].a2q);
  hcmd[p].fn=fspont; 
  eefd[p].y1n=fspont; eefd[p].wn1=0.25*fspont; eefd[p].wn2=eefd[p].wn1;
  yhcm[p]=fspont; yhcm1[p]=yhcm[p];
 }

 /* Initialization for the envelope output file */
 if (!HCMBank_OpenEnvelopeFile(inOutputFileName))
 {
	printf("\nERROR: the output file \"%s\" could not be opened for writing...\n", inOutputFileName);
 }
}

void hcmbank(void)
{
 int32_t p, compute_en;
 double zn1,fn1,new_w2,new_w;

 compute_en=((n & Nemask)==0);
 
 // 使用 low_ch 优化循环，注意 nmod 是全局变量
 for (p=low_ch[nmod];p<=nchan;p++)
 {
  zn1=hcmd[p].zn; fn1=hcmd[p].fn; 
  if (ybpf[p]+yref>0.0) hcmd[p].zn=ybpf[p]+yref; else hcmd[p].zn=0.0;
  
  hcmd[p].w1n=hcmd[p].g1q*(hcmd[p].zn+zn1)+hcmd[p].c1*hcmd[p].w1n; 
  new_w2=hcmd[p].w1n+hcmd[p].c2*hcmd[p].w2n;
  
  if (compute_en) 
  {hcmd[p].qn=hcmd[p].a1q*new_w2-hcmd[p].a2q*hcmd[p].w2n; 
   hcmd[p].qfac=0;
  }
  hcmd[p].w2n=new_w2;
  
  if (hcmd[p].zn<=0) hcmd[p].fn=0; 
  else if (hcmd[p].qn<=0) hcmd[p].fn=factor2*hcmd[p].zn; 
       else
       {if (hcmd[p].qfac==0) hcmd[p].qfac=fsat/pow(bias+sqrt(hcmd[p].qn),2.0); 
        hcmd[p].fn=hcmd[p].qfac*hcmd[p].zn;
       }
 
  eefd[p].y1n=eefd[p].g1*(hcmd[p].fn+fn1)+eefd[p].b*eefd[p].y1n; 
  new_w=eefd[p].g2*eefd[p].y1n-eefd[p].b1*eefd[p].wn1-eefd[p].b2*eefd[p].wn2;
  
  if (compute_en)
  {
	yhcm1[p]=yhcm[p]; yhcm[p]=new_w+2*eefd[p].wn1+eefd[p].wn2;
    // 确保 sEnvelopeFile 不为空
    if (sEnvelopeFile != NULL) {
	    fprintf(sEnvelopeFile,"%.10lf ",(yhcm[p] < 0) ? 0 : yhcm[p]);
    }
  }
  eefd[p].wn2=eefd[p].wn1; eefd[p].wn1=new_w;
 }
 
 if (compute_en && sEnvelopeFile != NULL) fprintf(sEnvelopeFile,"\n");
}