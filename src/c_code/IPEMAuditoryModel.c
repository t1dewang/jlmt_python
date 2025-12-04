// -----------------------------------------------------------------------------
//  IPEMAuditoryModel.c
// -----------------------------------------------------------------------------
//  Modernized for Cross-Platform Compatibility (Windows/Linux/macOS)
//  Fixed: 'long' replaced with 'int32_t', added explicit variable definitions
// -----------------------------------------------------------------------------

#include "IPEMAuditoryModel.h"
#include <string.h>
#include <stdint.h> 

int32_t mNumOfChannels;
double  mFirstFreq;
double  mFreqDist;
char    mInputFileName[256];
char    mInputFilePath[256];
char    mOutputFileName[256];
char    mOutputFilePath[256];
double  mSampleFrequency;
int32_t mSoundFileFormat;

// -----------------------------------------------------------------------------
//  AudiProg
// -----------------------------------------------------------------------------
extern int32_t AudiProg (int32_t inNumOfChannels, double inFirstFreq, double inFreqDist,
            const char* inInputFileName, const char* inInputFilePath,
            const char* inOutputFileName, const char* inOutputFilePath,
            double inSampleFrequency, int32_t inSoundFileFormat);

void IPEMAuditoryModel_SetDefaults(void);

const int32_t cDefNumOfChannels   = 40;
const double  cDefFirstFreq       = 2.0;
const double  cDefFreqDist        = 0.5;
const char* cDefInputFileName   = "input.wav";
const char* cDefOutputFileName  = "e8n00bin";
const double  cDefSampleFrequency = 20050;
const int32_t cDefSoundFileFormat = sffWav;

// -----------------------------------------------------------------------------
//	Setup
// -----------------------------------------------------------------------------
void IPEMAuditoryModel_Setup(int32_t inNumOfChannels,
                                    double inFirstFreq,
                                    double inFreqDist,
                                    const char* inInputFileName,
                                    const char* inInputFilePath,
                                    const char* inOutputFileName,
                                    const char* inOutputFilePath,
                                    double inSampleFrequency,
                                    int32_t inSoundFileFormat)
{
    IPEMAuditoryModel_SetDefaults();

    if (inNumOfChannels != -1)  mNumOfChannels = inNumOfChannels;
    if (inFirstFreq != -1.0)    mFirstFreq = inFirstFreq;
    if (inFreqDist != -1.0)     mFreqDist = inFreqDist;
    
    if ((inInputFileName != NULL) && (strlen(inInputFileName) != 0))    
        strcpy(mInputFileName, inInputFileName);
    
    if ((inInputFilePath != NULL) && (strlen(inInputFilePath) != 0))    
        strcpy(mInputFilePath, inInputFilePath);
    
    if ((inOutputFileName != NULL) && (strlen(inOutputFileName) != 0))  
        strcpy(mOutputFileName, inOutputFileName);
    
    if ((inOutputFilePath != NULL) && (strlen(inOutputFilePath) != 0))  
        strcpy(mOutputFilePath, inOutputFilePath);
    
    if (inSampleFrequency != -1.0)  mSampleFrequency = inSampleFrequency;
    if (inSoundFileFormat != -1)    mSoundFileFormat = inSoundFileFormat;
}

// -----------------------------------------------------------------------------
//	Process
// -----------------------------------------------------------------------------
int32_t IPEMAuditoryModel_Process()
{
    return AudiProg(mNumOfChannels, mFirstFreq, mFreqDist,
            mInputFileName, mInputFilePath,
            mOutputFileName, mOutputFilePath,
            mSampleFrequency, (mSoundFileFormat == sffWav) ? 2 : 3);
}

// -----------------------------------------------------------------------------
//	SetDefaults
// -----------------------------------------------------------------------------
void IPEMAuditoryModel_SetDefaults(void)
{
    mNumOfChannels = cDefNumOfChannels;
    mFirstFreq = cDefFirstFreq;
    mFreqDist = cDefFreqDist;
    strcpy(mInputFileName, cDefInputFileName);
    mInputFilePath[0] = '\0';
    strcpy(mOutputFileName, cDefOutputFileName);
    mOutputFilePath[0] = '\0';
    mSampleFrequency = cDefSampleFrequency;
    mSoundFileFormat = cDefSoundFileFormat;
}