/* audimod.c */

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

/***************************************************************************
    A U D I T O R Y  M O D E L  B A S E D  S P E E C H  A N A L Y S I S
 ***************************************************************************/
/* audimod.c */
/* Modernized for Cross-Platform Compatibility */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>

#include "audiprog.h"
#include "audimod.h"
#include "decimation.h"
#include "filterbank.h"
#include "hcmbank.h"
#include "ecebank.h" 
#include "cpu.h" 

#define width 16

static double      delay;             /* delay introduced by model    */
static parameters  par[width-1+1];            
static int32_t     par_ptr;           /* pointer to most recent frame */
static int32_t     one_byte;
static double      tend, tout;
static double      t, Tsmp;
static int32_t     pitch_delay;       /* get pitch from frame[n+pitch_delay] */
static int32_t     auto_factor;

extern void setup_omef(void);
extern void init_omef(void);
extern double omef(double x);

void setup_modules(void)
{
 startup_sigio(); 
 setup_omef(); 
 setup_filterbank();
 setup_decimation(); 
 setup_hcmbank(); 
}

void init_modules(const char* inOutputFileName)
{
 init_omef();
 init_decimation(); 
 init_filterbank(); 
 init_hcmbank(inOutputFileName); 
}

void finish_modules(void)
{
    finish_hcmbank();
}

int32_t specify_parameters(int32_t inNumOfChannels, double inFirstFreq, double inFreqDist, double inSampleFrequency)
{
    if (inNumOfChannels > max_nchan)
    {
        printf("ERROR:\nToo many channels! Max. = 40");
        return -1;
    }
    nchan = inNumOfChannels;    
    uc1 = inFirstFreq;          
    duc = inFreqDist;           
    fssig = inSampleFrequency/1000.0; 

    // KT 19991006 logic
    ndecim = 1; 
    Tse = 2.0/fssig; 

    Terl = Tframe/Nerl;
    return 0;
}

void scale_frame(int32_t *vuv, parameters frame)
{
 int32_t i;
 int32_t m; 

 if (par[par_ptr][nchan+1]!=0) 
    par[par_ptr][nchan+1]=fsmp/(par[par_ptr][nchan+1]);
 
 m=par_ptr-pitch_delay; 
 if (m<0) m=m+width;
 
 for (i=1;i<=npar_max;i++) frame[i]=par[m][i];
 frame[nchan+1]=par[par_ptr][nchan+1]; 
 frame[nchan+2]=par[par_ptr][nchan+2];
 if (frame[nchan+1]!=0) *vuv=1; else *vuv=0;
}

int32_t startup_audiprog(int32_t bytes, int32_t *nspect, int32_t *npar,
                      int32_t inNumOfChannels, double inFirstFreq, double inFreqDist, double inSampleFrequency)
{
 int32_t theResult = 0;
 one_byte=bytes; 
 theResult = specify_parameters(inNumOfChannels,inFirstFreq,inFreqDist,inSampleFrequency);
 if (theResult == 0)
 {
     setup_modules(); 
     delay=Tdecim+Tmodel; 
     printf("%s%7.3f%7.3f%7.3f%4d\n","Td,Tm,delay,Ne =",Tdecim,Tmodel,delay,Ne);
     *nspect=nchan; 
     *npar=nchan+Nerl+3;
 }
 return theResult;
}

void init_factor(text_line filename)
{
 double smax,sn;
 int32_t last;

 if (open_readfile(filename))
 {
   smax=0; sn=0; last=0;
   do
   {
     sn=new_sample(one_byte,&last);
     smax=max(smax,fabs(sn));
   }
   while (!last);
   // 避免除零
   if (smax == 0) factor = 1.0;
   else factor=max(1.0,0.75/smax);
   
   close_readfile(); 
 }
 else factor=1.0;
 printf("factor = %f\n",factor);
}

int32_t init_analysis(text_line filename, const char* inOutputFileName)
{
 int32_t m,p;

 if (auto_factor) init_factor(filename);
 init_modules(inOutputFileName); 
 n=0; nmod=0; t=0; tout=delay+Tframe; tend=0; 
 if (fsmp != 0) Tsmp=1.0/fsmp; else Tsmp=0.05; // 防止除零
 
 par_ptr=0; 
 for (m=0;m<=width-1;m++) for (p=1;p<=nchan+Nerl+3;p++) par[m][p]=0;
 return open_readfile(filename);
}

void finish_analysis(void)
{
    finish_modules();
}

int32_t one_frame(int32_t *last, parameters frame)
{
 int32_t cnt;
 int32_t vuv;
 double sn;

 if (tend!=0) *last=1; else *last=0; 
 if (n==0) cnt=shift+1; else cnt=1;
 do
 {if (*last) sn=0;
  else 
  {sn=factor*new_sample(one_byte,last);
   if (*last) {tend=n*Tsmp+delay+2*Tframe; close_readfile();}
  }
  
  // 核心计算循环
  sn=omef(sn); 
  decimate(sn); 
  filterbank(); 
  hcmbank(); 

  if (fsmp!=fssig) 
  {sn=0; n++; t=t+Tsmp; 
   nmod++; if (nmod==max_step) nmod=0;
   decimate(sn); 
   filterbank(); 
   hcmbank(); 
  }
  
  n++; t=t+Tsmp; nmod++; if (nmod==max_step) nmod=0;
  
  if (((n & Nemask)==0) && (t>=tout))  
  {if (par_ptr==width-1) par_ptr=0; else par_ptr++;

   scale_frame(&vuv,frame); 

   tout=tout+Tframe;
   cnt--;
  } 
 }
 while (cnt>0);
 
 if ((tend!=0) && (tout>=tend)) *last=1; else *last=0;
 return vuv;
}