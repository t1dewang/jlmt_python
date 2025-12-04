/* command.c */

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

/* command.c */
/* Modernized for Cross-Platform Compatibility */

#include "command.h" 

cmnd_modes cmnd_mode=normal;
int32_t    submit_mode=0;
srcds      cmnd_src=inpt;
int32_t    nr_of_seq;
int32_t    seq_cntr;
int32_t    read_ptr;
int32_t    write_ptr;
text_line  answer;
text_line  item;
FILE       *seq_buffer;
FILE       *ascii_file;
FILE       *out_file;
FILE       *readfile;
FILE       *writefile;
text_line  tmp_filename;

#if !defined(_WIN32)
int32_t remove_uncompressed_file=0;
#endif 

int32_t round_int(double a)
{
 int32_t i;
 if (a<0) a=a-0.5;
 else a=a+0.5;
 i=(int32_t) a;
 return i;
}

int32_t strindex(const char *s,const char *t)
{
 int32_t i,j,k;

 for (i=0;s[i]!='\0';i++)
 {for (j=i,k=0;((t[k]!='\0') && (s[j]==t[k]));j++,k++) ;
  if ((k>0) && (t[k]=='\0')) return i;
 }
 return -1;
}

void substr(char *resstring,const char *origstring, int32_t start, int32_t length)
{
 int32_t n;
 for (n=start;n<(start+length);n++) resstring[n-start]=origstring[n];
 resstring[length]='\0';
}

void get_string(srcds source,const char *question)
{
 if (source!=none) 
 {if (source==usual) source=cmnd_src;
  switch (source) 
  {case inpt:   if (!submit_mode) printf("%s",question); 
                // [建议] gets 是极其危险的，但在老代码复现中暂时保留，
                // 如果编译器报错，可改为 fgets(answer, maxstrlen, stdin);
                // 这里为了保持原逻辑不动。
                if (fgets(answer, maxstrlen, stdin)) {
                    // 去除换行符
                    answer[strcspn(answer, "\n")] = 0;
                }
                break;
   case ascii:  fgets(answer,maxstrlen,ascii_file); 
                if (feof(ascii_file)) strcpy(answer,""); break;
   case buffer: fgets(answer,maxstrlen,seq_buffer); 
                if (feof(seq_buffer)) {strcpy(answer,""); fclose(seq_buffer);}
                break;
   default:     strcpy(answer,""); break;
  }   
  if (cmnd_mode==read_seq) fprintf(seq_buffer,"%s\n",answer);
 }
}
 
void get_cmnd(const char *question)
{
 if (cmnd_mode==read_seq) 
 {if (!((cmnd_src==ascii) && feof(ascii_file))) 
  {strcpy(answer,"seq : "); strcat(answer,question);
   get_string(usual,answer);
  } 
  if (cmnd_src!=ascii) {if (strlen(answer)==0) cmnd_mode=normal;} 
  else if (feof(ascii_file)) {fclose(ascii_file); cmnd_mode=normal;}
 }
 if (cmnd_mode==exec_seq) 
 {if (!feof(seq_buffer)) get_string(usual," ");
  else if (seq_cntr==nr_of_seq) cmnd_mode=normal;
       else 
       {seq_cntr++; 
        fclose(seq_buffer); seq_buffer=fopen("seq_buffer","rb"); 
        get_string(usual," ");
       }
 }
 if (cmnd_mode==normal) 
 {cmnd_src=inpt; get_string(usual,question);} 
}
 
int32_t first_item(void)
{
 int32_t  nchar,ptr,ptr2;
 char htab='\t';
 char nlin='\n';
 char carr='\r'; 
 int  comma,blanc;

 nchar=(int32_t)strlen(answer); strcpy(item,""); 
 if (nchar!=0)  
 {ptr= -1; 
  do
  {ptr++;
   comma=(answer[ptr]==',');
   blanc=((answer[ptr]==' ') || (answer[ptr]==htab) || (answer[ptr]==nlin) 
          || (answer[ptr]==carr));
  }
  while ((ptr!=nchar) && blanc);

  if (comma || blanc) ptr2=ptr;
  else
  {ptr2=ptr-1;
   do
   {ptr2++;
    comma=(answer[ptr2]==',');
    blanc=((answer[ptr2]==' ') || (answer[ptr2]==htab) || (answer[ptr2]==nlin) 
           || (answer[ptr2]==carr));
   }
   while ((ptr2!=nchar) && !comma && !blanc);
   if (comma || blanc) substr(item,answer,ptr,ptr2-ptr);
   else substr(item,answer,ptr,ptr2-ptr+1);
  }

  if (ptr2==nchar) strcpy(answer,""); 
  substr(answer,answer,ptr2+1,nchar-ptr2);
 }
 if (strlen(item)!=0) return 1; else return 0;
}
 
void uppercase(char *string)
{int n;
 n=0;
 while ((string[n]=toupper(string[n]))!='\0') ++n;
}

void lowercase(char *string)
{int n;
 n=0;
 while ((string[n]=tolower(string[n]))!='\0') ++n;
}

int32_t item_ok(int32_t size,const char *keywords)
{char *ptri;
 int32_t srange,pos;
 text_line dummy;

 srange=(int32_t)strlen(keywords);
 if (strlen(item)>(size_t)size) substr(item,item,0,size);
 uppercase(item); strcpy(dummy," "); strcat(dummy,item); strcpy(item,dummy);
 ptri=strstr(keywords,item);
 if (ptri==NULL) return 0;
 else
 {pos=(int32_t)(ptri-keywords); if ((pos+size)>srange) size=srange-pos;
  substr(item,keywords,pos,size); return 1;
 }
}
 
void get_sequence(char *fname)
{
 if (cmnd_mode!=normal)
 {printf("Invalid sequence definition request\n");
  cmnd_mode=normal;
  if (cmnd_src==ascii) fclose(ascii_file); cmnd_src=inpt;
 }
 else 
 {cmnd_mode=read_seq; fclose(seq_buffer); 
  seq_buffer=fopen("seq_buffer","wb"); 
  if (strlen(fname)==0) cmnd_src=inpt;
  else {cmnd_src=ascii; ascii_file=fopen(fname,"rb");} 
 }   
}
 
void put_sequence(char *fname)
{
 if (cmnd_mode!=normal)
 {printf("Invalid sequence output request\n"); cmnd_mode=normal;}
 else 
 {fclose(seq_buffer); seq_buffer=fopen("seq_buffer","rb"); 
  strcpy(answer,fname);
  if (feof(seq_buffer)) printf("No sequence defined\n"); 
  else if (first_item()) ascii_file=fopen(item,"wb"); 
  fgets(answer,maxstrlen,seq_buffer);
  while (!feof(seq_buffer))
  {if (strlen(item)!=0) fprintf(ascii_file,"%s\n",answer);
   else fprintf(out_file,"%s\n",answer);
   fgets(answer,maxstrlen,seq_buffer);
  }
 } 
 if (strlen(item)!=0) fclose(ascii_file); else fprintf(out_file,"\n"); 
}
 
void execute_sequence(int32_t nseq)
{
 if (cmnd_mode!=normal)
 {printf("Invalid sequence execution request\n"); 
  cmnd_mode=normal;
 } 
 else 
 {nr_of_seq=nseq; seq_cntr=1; fclose(seq_buffer);
  seq_buffer=fopen("seq_buffer","rb");
  if (feof(seq_buffer)) printf("No sequence defined\n");
  else {cmnd_mode=exec_seq; cmnd_src=buffer;}
 }
}
 
int32_t get_integers(srcds io,const char *question,
                    int32_t *i1, int32_t *i2, int32_t *i3, int32_t *i4)
{text_line question1;

 strcpy(question1,question);
 sprintf(item,"%6d%6d%6d%6d",*i1,*i2,*i3,*i4);
 strcat(question1," ("); strcat(question1,item); strcat(question1," ) = ");
 get_string(io,question1); 
 if (cmnd_mode!=read_seq) 
 {if (strlen(answer)==0) return 0;
  else 
  {if (first_item()) 
    if ((item[0]=='-') || (item[0]=='+') || (item[0]>='0' && item[0]<='9'))
     *i1=atoi(item);
   if (first_item()) 
    if ((item[0]=='-') || (item[0]=='+') || (item[0]>='0' && item[0]<='9'))
     *i2=atoi(item);
   if (first_item()) 
    if ((item[0]=='-') || (item[0]=='+') || (item[0]>='0' && item[0]<='9'))
     *i3=atoi(item);
   if (first_item()) 
    if ((item[0]=='-') || (item[0]=='+') || (item[0]>='0' && item[0]<='9'))
     *i4=atoi(item);
   return 1;
  }
 }
 return 1;
}
 
int32_t get_reals(srcds io,const char *question,
                 double *r1,double *r2,double *r3,double *r4)
{text_line question1;

 strcpy(question1,question);
 sprintf(item,"%6.3g%6.3g%6.3g%6.3g",*r1,*r2,*r3,*r4);
 strcat(question1," ("); strcat(question1,item); strcat(question1," ) = ");
 get_string(io,question1);
 if (cmnd_mode!=read_seq) 
 {if (strlen(answer)==0) return 0;
  else
  {if (first_item()) 
    if ((item[0]=='-') || (item[0]=='+') || (item[0]=='.') ||
     (item[0]>='0' && item[0]<='9')) *r1=atof(item);
   if (first_item())
    if ((item[0]=='-') || (item[0]=='+') || (item[0]=='.') ||
     (item[0]>='0' && item[0]<='9')) *r2=atof(item);
   if (first_item())
    if ((item[0]=='-') || (item[0]=='+') || (item[0]=='.') ||
     (item[0]>='0' && item[0]<='9')) *r3=atof(item);
   if (first_item())
    if ((item[0]=='-') || (item[0]=='+') || (item[0]=='.') ||
     (item[0]>='0' && item[0]<='9')) *r4=atof(item);
   return 1;
  }
 }
 return 1;
}
 
int32_t get_one_name(srcds io,const char *question, char *fname)
{text_line tmp,question1;

 strcpy(question1,question); strcpy(tmp,"");
 if (strlen(fname)>=0) if (strlen(fname)<=maxstrlen) strcpy(tmp,fname);
 strcat(question1," ("); strcat(question1,tmp); strcat(question1,") = ");
 get_string(io,question1);
 if (cmnd_mode!=read_seq)
 {if (strlen(answer)==0) {strcpy(fname,tmp); return 0;}
  else if (first_item()) strcpy(fname,item);
  return 1;
 }
 return 1;
}

int32_t get_one_integer(srcds io,const char *question, int32_t *i)
{text_line question1;

 strcpy(question1,question);
 if (io!=none)
 {sprintf(item,"%d",*i);
  strcat(question1," ("); strcat(question1,item); strcat(question1," ) = ");
  get_string(io,question1);
 }
 if (cmnd_mode!=read_seq)
 {if (strlen(answer)==0) return 0;
  else if (first_item())
   if ((item[0]=='-') || (item[0]=='+') || (item[0]>='0' && item[0]<='9'))
    *i=atoi(item);
 }
 return 1;
}

int32_t get_one_real(srcds io,const char *question,double *r)
{text_line question1;

 strcpy(question1,question);
 if (io!=none)
 {sprintf(item,"%g",*r);
  strcat(question1," ("); strcat(question1,item); strcat(question1," ) = ");
  get_string(io,question1);
 }
 if (cmnd_mode!=read_seq)
 {if (strlen(answer)==0) return 0;
  else if (first_item())
   if ((item[0]=='-') || (item[0]=='+') || (item[0]=='.') ||
    (item[0]>='0' && item[0]<='9')) *r=atof(item); 
 }
 return 1;
}

int32_t open_readfile(const char *filename)
{
#if !defined(_WIN32)
 text_line tmp;
#endif 

 readfile=fopen(filename,"rb");
#if defined(_WIN32)
 if (readfile==NULL)
 {printf("error opening %s\n",filename); return 0;}
#else
 remove_uncompressed_file=0;
 if (readfile==NULL)
 {strcpy(tmp,filename); strcat(tmp,".Z");
  if ((readfile=fopen(tmp,"rb"))) 
  {fclose(readfile); 
   strcpy(tmp,"cp "); strcat(tmp,filename); strcat(tmp,".Z rfxxx.xxx.Z");
   // system(tmp); // [注] 暂时保留或注释掉，取决于你是否真的在处理压缩文件
   // strcpy(tmp,"uncompress rfxxx.xxx.Z");
   // system(tmp);
   // strcpy(tmp,"rfxxx.xxx");
   // readfile=fopen(tmp,"rb");
   // remove_uncompressed_file=1;
   
   // [修复] 为了安全，这里如果找不到文件直接返回0，避免调用不安全的 system
   printf("error opening %s (compression logic disabled)\n", filename);
   return 0;
  }
  else {printf("error opening %s\n",filename); return 0;}
 }
#endif 
 read_ptr=0; return (!feof(readfile));
}

int32_t open_writefile(const char *filename)
{
 writefile=fopen(filename,"wb");
 write_ptr=0; 
 if (writefile!=NULL) return 1; else return 0;
}

void close_readfile(void)
{
#if !defined(_WIN32)
 // text_line tmp;
#endif 

 if (readfile) fclose(readfile);
 read_ptr=0;
#if !defined(_WIN32)
 // if (remove_uncompressed_file) {strcpy(tmp,"rm rfxxx.xxx"); system(tmp);}
#endif 
}

void close_writefile(void)
{
 if (writefile) fclose(writefile);
 write_ptr=0;
}