// --------------------------------------------------------------------------------
//  IPEMAuditoryModel.h									Koen Tanghe - 19990526
// --------------------------------------------------------------------------------
//  This class implements a simulation of the human ear and is just a wrapper for 
//  the (partly adapted) C-files coded by the Speech Processing Department of the 
//  University of Ghent (Prof. J-P Martens).
//
//  How it works:
//
//  sound file ---> Auditory Model ---> envelope file
//
//  The sound file is processed into a file representing the envelopes of the
//  neural firing probabilities for different frequency bands (channels).
//  The number of columns in the output file equals the number of channels.
// --------------------------------------------------------------------------------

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

/* Edited by Stefan Tomic (sttomic@ucdavis.edu) to compile as C code
   This was done to simplify compilation in Linux
   3/3/2005
 */




// --------------------------------------------------------------------------------
//  IPEMAuditoryModel.h
// --------------------------------------------------------------------------------
//  Modernized for Cross-Platform Compatibility (Windows/Linux/macOS)
//  Fixed: 'long' type ambiguity replaced with fixed-width 'int32_t'
// --------------------------------------------------------------------------------

#ifndef IPEM_AUDITORY_MODEL_H
#define IPEM_AUDITORY_MODEL_H

#include <stdlib.h>
#include <stdint.h> // [新增] 引入标准整数类型

enum { sffWav = 0, SffSnd };

// -----------------------------------------------------------------------------
// [重要修改] 全局变量声明 (使用 extern)
// -----------------------------------------------------------------------------
// 原代码直接在这里定义变量，会导致 "multiple definition" 链接错误。
// 我们加上 extern，表示这些变量的内存在 .c 文件中分配。
// 同时将 long 修改为 int32_t 以匹配 Linux/Mac 上的预期大小。
// -----------------------------------------------------------------------------

extern int32_t  mNumOfChannels;     // 原 long -> int32_t
extern double   mFirstFreq;
extern double   mFreqDist;

extern char     mInputFileName[256];
extern char     mInputFilePath[256];
extern char     mOutputFileName[256];
extern char     mOutputFilePath[256];

extern double   mSampleFrequency;
extern int32_t  mSoundFileFormat;   // 原 long -> int32_t

// -----------------------------------------------------------------------------
// 函数声明 (方便 Cython 或其他 C 代码调用)
// -----------------------------------------------------------------------------
void IPEMAuditoryModel_Setup(int32_t inNumOfChannels,
                             double inFirstFreq,
                             double inFreqDist,
                             const char* inInputFileName,
                             const char* inInputFilePath,
                             const char* inOutputFileName,
                             const char* inOutputFilePath,
                             double inSampleFrequency,
                             int32_t inSoundFileFormat);

int32_t IPEMAuditoryModel_Process(void);

#endif // IPEM_AUDITORY_MODEL_H



