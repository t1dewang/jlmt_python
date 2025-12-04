/* sigio.h */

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

/* sigio.h */
/* Modernized for Cross-Platform Compatibility */

#if !defined( SIGIO_H )
#define SIGIO_H

#include <stdint.h> /* [新增] 引入标准整数类型 */

extern void startup_sigio(void);
extern double expansion(int32_t indx);
extern int32_t compression(double x);
extern double new_sample(int32_t bytes, int32_t *last);
extern void write_sample(int32_t bytes, int32_t last, double x);
extern void set_sigioread_format(int32_t format);

#endif /* !defined( SIGIO_H ) */
