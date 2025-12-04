/* cpu.h */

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

/* cpu.h */
/* Modernized for Cross-Platform Compatibility */

#if !defined( CPU_H )
#define CPU_H

#include <stdint.h> /* [新增] 引入标准整数类型 */
#include "../library/pario.h" /* [修改] 引用路径修正 */

extern void setup_cpu(void);
extern void init_cpu(void);
extern void cpu(void);
extern void results(double dt, parameters par);

#endif /* !defined( CPU_H ) */

