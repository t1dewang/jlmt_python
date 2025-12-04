/* audimod.h */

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

/* audimod.h */
/* Modernized for Cross-Platform Compatibility */

#if !defined( AUDIMOD_H )
#define AUDIMOD_H

#include <stdint.h>
#include "../library/command.h"
#include "../library/pario.h"

extern int32_t startup_audiprog(int32_t bytes, int32_t *nspect, int32_t *npar,
                                int32_t inNumOfChannels, double inFirstFreq, 
                                double inFreqDist, double inSampleFrequency);

extern int32_t init_analysis(text_line filename, const char* inOutputFileName);
extern int32_t one_frame(int32_t *last, parameters frame);
extern void finish_analysis(void);

#endif /* !defined( AUDIMOD_H ) */

