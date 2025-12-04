/* audiprog.c */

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

/* adapted KT 19990802 */
/* Processes one sound file  */

/***************************************************************************
    A U D I T O R Y  M O D E L  B A S E D  S P E E C H  A N A L Y S I S
 ***************************************************************************/

/* audiprog.c */
/* Modernized for Cross-Platform Compatibility */

#include <stdint.h>
#include <string.h>
#include <stdio.h>

// [修改] 引用路径调整
#include "../library/filenames.h" 
#include "audiprog.h"
#include "audimod.h" 

static text_line infile,outfile;
static int bytes;
static int w,w1,w2;

static text_line s;

double  Tdecim;     /* delay introduced by decimation unit (ms)  */
double  Tmodel;     /* delay introduced by rest of model (ms)    */
double  fsmp=20.0;  /* internal sampling frequency = 1/Tsmp      */
double  fssig=10.0; /* signal sampling frequency                 */
double  Tframe=10;  /* time between successive frames (ms)       */
int     ndecim;     /* number of decimation filters to use       */
double  Tse;        /* time between successive envelope samples  */
int     Ne;         /* Tsmp for envelope / Tsmp of model         */
int     Nemask;     /* Ne-1 = mask for MOD replacement           */
int     Nerl=5;     /* number of erl samples per frame           */
double  Terl;       /* time between erl samples in frame         */
int     shift;      /* pitch comes from SHIFT frames behind      */
int     nchan=20;   /* number of filterbank channels             */
double  uc1=2.0;    /* ucp of first channel                      */
double  duc=0.85;   /* spacing between succesive ucp's           */
int     n;          /* time index                                */

rvector fc;         /* BPF central frequencies                   */
rvector uc;         /* corresponding critical band units         */
ivector x2;         /* is there a need to upsample after BPF?    */
ivector step;       /* time steps used in analysis channels      */
ivector stepmask;   /* stepmask=step-1 = mask for MOD replacement*/

int     max_step;   /* maximum step encountered in channels      */
int     nmod;       /* time modulo max_step                      */
int     low_ch[16]; /* lowest channel to process for different   */
                    /* values of nmod                            */

double  decim[5+1]; /* decimation products                       */
ivector indx;       /* index in decimation product array         */
rvector ybpf;       /* BPF outputs at multiples of step.Tsmp     */

rvector yhcm;       /* HCM outputs at multiples of Tse           */
rvector yhcm1;      /* previous HCM outputs at multiples of Tse  */
rvector ev,erl;     /* virtual tone, roughness+loudness comps.   */
rvector prev_erl;   /* previous roughness+loudness components    */
rvector yres;       /* xxx outputs at multiples of step.Tsmp     */
double  factor;     /* multiplication factor for input samples   */


// [修改] long -> int32_t
int32_t analyse_signal(const char* inOutputFile)
/**********************************************************************
    The signal is supposed to be surrounded by two silent intervals 
    of at least 20 ms long.
 **********************************************************************/
{
 int        vuv;
 int        last;
 parameters frame; // [警告] parameters 结构体定义在 pario.h 中，也必须检查那里有没有 long！

 if (!init_analysis(infile, (char*)inOutputFile)) return -1; // 强转消除 const 警告

 printf("Analysing %s\n",infile); 
 if (!open_writefile(outfile)) 
 {printf("\nerror opening %s\n",outfile); return -1;}
 do 
 {vuv=one_frame(&last,frame);
  write_frame(vuv,nspect,frame);
 } 
 while (!last);
 close_writefile(); 
 printf("nsamp: %d\n",n);
 finish_analysis();	
 
 return 0;
}

// [修改] long -> int32_t
void file_information(int32_t inSoundFileFormat)
{
 int w;
 w=1;
 strcpy(output_extension,".audi");

 w = inSoundFileFormat;
 if (w != 2) { printf("KT MUST CHECK NON-WAV FORMAT !!!!!!!!!!!!\n"); } 
 bytes=(w==1);
 strcpy(filename_prefix,"");
 if (w>1) set_sigioread_format(w);
 factor=1.0;
}

// -----------------------------------------------------------------------------
//  AudiProg
// -----------------------------------------------------------------------------
// [修改] 入口函数：所有的 long 参数和返回值全部改为 int32_t

int32_t AudiProg (int32_t inNumOfChannels, double inFirstFreq, double inFreqDist,
			const char* inInputFileName, const char* inInputFilePath,
			const char* inOutputFileName, const char* inOutputFilePath,
			double inSampleFrequency, int32_t inSoundFileFormat)
{
    // [修改] 局部变量类型修正
	int32_t theLength = 0;
	int32_t theResult = 0;
	char theOutputFile[256]; 

	file_information(inSoundFileFormat); 
	
	// Setup input file
	if (inInputFilePath == NULL) theLength = 0;
    else theLength = (int32_t)strlen(inInputFilePath);

	if (theLength == 0) infile[0] = '\0';
	else
	{
		strcpy(infile,inInputFilePath);
		strcat(infile,"/");
	}
	strcat(infile,inInputFileName);
	
	// Setup output file
    if (inOutputFilePath == NULL) theLength = 0;
    else theLength = (int32_t)strlen(inOutputFilePath);

	if (theLength == 0) theOutputFile[0] = '\0';
	else
	{
		strcpy(theOutputFile,inOutputFilePath);
		strcat(theOutputFile,"/");
	}
	strcat(theOutputFile,inOutputFileName);

	strcpy(outfile,"outfile.dat");

    // [注意] 这里的 startup_audiprog 如果在 pario.h 中定义，
    // 请务必确认它是否接受 int 指针。我们这里传入的是 int32_t 变量的地址。
	theResult = startup_audiprog(bytes,&nspect,&nr_of_par,
								 inNumOfChannels,inFirstFreq,inFreqDist,inSampleFrequency);
	if (theResult != 0) return theResult;

	return analyse_signal(theOutputFile);
}