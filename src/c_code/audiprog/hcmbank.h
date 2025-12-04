/* hcmbank.h */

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

/* hcmbank.h */
/* Modernized for Cross-Platform Compatibility */

#if !defined( HCMBANK_H )
#define HCMBANK_H

#include <stdint.h> /* [新增] 引入标准整数类型 */

extern void setup_hcmbank(void);
extern void init_hcmbank(const char* inOutputFileName);
extern void hcmbank(void);
extern void finish_hcmbank(void);

// [新增] 辅助函数，确保其他模块也能正确访问文件关闭逻辑
extern int32_t HCMBank_OpenEnvelopeFile(const char* inFileNameWithPath);
extern void HCMBank_CloseEnvelopeFile(void);

#endif /* !defined( HCMBANK_H ) */
