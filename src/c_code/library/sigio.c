/* sigio.c */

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

/*********************************************************************

    READ AND WRITE SIGNAL FILES IN DSPS FORMAT

    format description
        char 1    : * number of  datawords (I2 format)
        char 2    : *
	char 2i+1 : lsp of (2 or 6 bit)
	char 2i+2 : msp of (6 bit)
    storage of samples
        either compressed (8 bit) or not (12 bit)

 ************** list of routines and their function ******************

    compression(x,xmax) : positive integer function
      if x >  0 : compression := 256-ctab[2047*x/xmax]
         x <= 0 : compression := ctab[-2047*x/xmax]
      with ctab[i] = 127*ln(1+mu*i/2047)/ln(1+mu)      (i=0,...,2047)
    expansion(indx) : real function
      if indx = 0..127   : expansion := -etab[indx]
               = 128..255 : expansion :=  etab[256-indx]
      with etab[i] = (exp(i*(1+mu)/127 -1) / mu      (i=0,..,128)
    new_sample(bytes,last) : real
      Read a sample sn (byte or 12-bit word) from readfile, and
      assume it is in the range (-1,+1). The boolean LAST is set as
      soon as the last sample of the file is read
    write_sample(bytes,last_sample,x)
      Write a sample x (in -1,+1) to writefile. Use the byte or 12-bit
      representation. The samples are accumulated until there are
      32 of them, before they are written. If last_sample is true, the
      routine will immediately write the samples accumulated so far.

 *********************************************************************/

/* sigio.c */
/* Modernized for Cross-Platform Compatibility */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "command.h"
#include "sigio.h"

#define  mu  100.0

#define  BYTE unsigned char
 
double etab[128+1]; 
int32_t ctab[2048+1];
BYTE   rbuf[66+1];
BYTE   tbuf[66+1];
BYTE   wbuf[66+1];

// [修改] int -> int32_t
int32_t eo_rbuf=0; 
int32_t unsig;
int32_t size;
int32_t wavefiles=0;
int32_t binary;
int32_t msb_first;

// [新增] 辅助函数声明
int32_t round_int(double a); // 确保 command.c 里有这个，或者链接时能找到

void set_sigioread_format(int32_t format)
{
 wavefiles=0;
 switch (format)
 {case 2: wavefiles=1; break;
  case 3: binary=1; unsig=0; size=2; msb_first=1; break;
  case 5: binary=1; unsig=0; size=2; msb_first=0; break;
  case 4: binary=1; unsig=0; size=1; break;
  default: binary=0;
 }
}

void startup_sigio(void)
{
 double rx;
 int32_t i;

 rx=127.0/log(1.0+mu);
 for (i=0;i<=127;i++) etab[i]=(exp(i/rx)-1.0)/mu;
 for (i=0;i<=2047;i++) ctab[i]=round_int(rx*log(1.0+mu*i/2047.0));
 etab[128]=etab[127]; ctab[2048]=ctab[2047];
}
 
double expansion(int32_t indx)
{
 if (indx>127) {indx=256-indx; return etab[indx];} 
 else {return -etab[indx];}
} 

int32_t compression(double x)
{
 int32_t i;

 i=round_int(2047.0*x); 
 if (i>2047) i=2047; else if (i<-2047) i=-2047;
 if (i<=0) return ctab[-i];
 else
 {i=256-ctab[i];
  if (i==256) return 0; else return i;
 }
}
 
void read_header(void)
{
 BYTE c4[4];
 BYTE c2[2];

 fread(&c4,1,4,readfile); /* 1 */
 fread(&c4,1,4,readfile); /* 2 */
 fread(&c4,1,4,readfile); /* 3 */
 fread(&c4,1,4,readfile); /* 4 */
 fread(&c4,1,4,readfile); /* 5 */
 fread(&c2,1,2,readfile); /* 6 */
 fread(&c2,1,2,readfile); /* 7 */
 fread(&c4,1,4,readfile); /* 8 */

 printf("sampling frequency (hexa): %d %d %d %d\n",c4[0],c4[1],c4[2],c4[3]);

 fread(&c4,1,4,readfile); /* 9 */
 fread(&c2,1,2,readfile); /* 10 */
 fread(&c2,1,2,readfile); /* 11 */

 printf("sample width: %d\n",c2[0]);

 switch (c2[0])
 {case 8: unsig=1; size=1; break;
  case 16: unsig=0; size=2; break;
  case 32: unsig=0; size=4; break;
 }
 fread(&c4,1,4,readfile); /* 12 */
 fread(&c4,1,4,readfile); /* 13 */

 // [注意] WAV文件大小通常是小端序，这里手动重组比依赖指针强转安全
 eo_rbuf=c4[0]+256*(c4[1]+256*(c4[2]+256*(c4[3])));
}

void read_new_record(void)
{
 int32_t nwrd;

 if (feof(readfile)) eo_rbuf=0;
 else
 {
  // 注意：rbuf 大小为 67，fscanf 读取要小心溢出
  if (fscanf(readfile,"%66s\n",rbuf) == 1) { // 限制读取长度
      read_ptr=2;
      nwrd=10*(rbuf[0]-'0')+(rbuf[1]-'0');
      eo_rbuf=2*nwrd+2-1;
  } else {
      eo_rbuf=0;
  }
 }
}
 
double one_wave_sample(int32_t *last)
{
 BYTE c2[2];
 BYTE c1;
 BYTE c4[4];
 // [关键修复] i 和 i2 必须是确定的位数
 int16_t i; 
 int32_t i2;
 double x;

 if (!read_ptr) read_header();
 if (read_ptr>=eo_rbuf) {*last=1; return 0;}
 switch (size)
 {case 1: fread(&c1,1,size,readfile); read_ptr++;
          i=(int8_t)c1; // 视为有符号8位
          x=(double)i/256.00; // 这里的逻辑可能原始代码就是除以256
          *last=0; return x;
          break;
  case 2: fread(&c2,1,size,readfile); read_ptr+=2;
          // WAV 是小端序
          i2 = (int16_t)(c2[0] | (c2[1] << 8));
          x=(double)i2/32768.0;
          *last=0; return x;
          break;
  case 4: fread(&c4,1,size,readfile); read_ptr+=4;
          // 原代码逻辑比较奇怪，这里尽量保持原意，但用更安全的写法
          // 原意似乎是读取高16位？或者是某种特殊的 float 转换？
          // 假设是 32位 PCM
          {
              int32_t val32 = (int32_t)(c4[0] | (c4[1] << 8) | (c4[2] << 16) | (c4[3] << 24));
              // 模拟原代码：x = val32 / 65536.0 (这看起来像定点数)
              // 这里如果原代码有特殊逻辑，我们尽量保留其数学行为
              // 原代码：i2=c4[1]*256+c4[0]; x=... 看起来是先取低16位
              
              // 让我们严格复刻原代码的数学逻辑，但用安全类型
              int32_t low_part = c4[1]*256 + c4[0];
              int32_t high_part = c4[2] + 256*c4[3]; // 注意原代码是 c4[2]+256*c4[3]
              
              x = (double)low_part / 65536.0;
              x += (double)high_part;
              x = x / 32768.0;
              if (x >= 1.0) x = x - 2.0;
          }
          *last=0; return x;
          break;
 }
 printf("-- Error in SIGIO (one_wave_sample), please check\n"); return 0;
}

double one_binary_sample(int32_t *last)
{
 static BYTE c2[2];
 static BYTE c1;
 BYTE c2vol[2];
 BYTE c1vol;
 int16_t i;
 double x;

 if (!read_ptr) {if (size==2) fread(&c2,1,size,readfile); 
                 else fread(&c1,1,size,readfile); 
                 read_ptr++;}
 if (feof(readfile)) {*last=1; return 0;}
 else
 {switch (size)
  {case 1: fread(&c1vol,1,size,readfile);
           i=(int8_t)c1; 
           x=(double)i/128.0;
           if (feof(readfile)) {*last=1; eo_rbuf=read_ptr; return x;} 
           else {*last=0; c1=c1vol; return x;}
           break;
   case 2: fread(&c2vol,1,size,readfile);
           if (msb_first) i = (int16_t)((c2[0] << 8) | c2[1]); 
           else i = (int16_t)(c2[0] | (c2[1] << 8));
           
           x=(double)i/32768.0;
           if (feof(readfile)) {*last=1; eo_rbuf=read_ptr; return x;}
           else {*last=0; c2[0]=c2vol[0]; c2[1]=c2vol[1]; return x;}
           break;
  }
 }
 printf("-- Error in SIGIO (one_binary_sample), please check\n"); return 0;
}

double new_sample(int32_t bytes, int32_t *last)
{
 int32_t ixn;

 if (binary) return one_binary_sample(last);
 if (wavefiles) return one_wave_sample(last);

 if (read_ptr==0) read_new_record(); 
 *last=0;
 if (read_ptr>=eo_rbuf) {*last=1; return 0;}
 else
 {ixn=rbuf[read_ptr]-'0'+64*(rbuf[read_ptr+1]-'0');
  read_ptr=read_ptr+2; 
  if (read_ptr>eo_rbuf) read_ptr=0;
  if (bytes) {return expansion(ixn / 16);}
  else {if (ixn>=2048) ixn=ixn-4096; return (double)ixn/2048.0;} 
 }
}

void BYTE_substr(BYTE *resstring,const BYTE *origstring, int32_t start, int32_t length)
{
 int32_t n;
 for (n=start;n<(start+length);n++) resstring[n-start]=origstring[n];
 resstring[length]='\0';
}
 
void write_new_record(void)
{
 int32_t nbyt,nwrd;
 BYTE dum[66+1];

 nbyt=write_ptr; nwrd=(nbyt / 2)-1;
 tbuf[1]=(nwrd / 10)+'0'; tbuf[2]=(nwrd % 10)+'0';
 BYTE_substr(dum,tbuf,1,nbyt);
 fprintf(writefile,"%s\n",dum); write_ptr=0;
}

void write_sample(int32_t bytes, int32_t last, double x)
{
 int32_t ixn;

 if (bytes) ixn=16*compression(x);
 else 
 {ixn=round_int(2047.0*x);
  if (ixn>2047) ixn=2047; else if (ixn<-2048) ixn=-2048;
  if (ixn<0) ixn+=4096;
 }
 if (write_ptr==0) write_ptr=2;
 tbuf[write_ptr+1]=(ixn % 64)+'0';
 tbuf[write_ptr+2]=(ixn / 64)+'0'; write_ptr+=2;
 if ((last) || (write_ptr>=66)) write_new_record();
}