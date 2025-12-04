/* decimation.h */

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

/* decimation.h */
/* Modernized for Cross-Platform Compatibility */

#if !defined( DECIMATION_H )
#define DECIMATION_H

#include <stdint.h> /* [新增] 引入标准整数类型 */

extern void setup_decimation(void);
extern void setup_omef(void);
extern void init_decimation(void);
extern void init_omef(void);
extern void decimate(double xn);
extern double omef(double xn);

#endif /* !defined( DECIMATION_H ) */
