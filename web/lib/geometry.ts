import type { Design } from './api';
export function airfoilPoints(shape: Pick<Design, 'm' | 'p' | 't'>, count = 90) {
  const x = Array.from({length: count}, (_, i) => (1-Math.cos(Math.PI*i/(count-1)))/2);
  const pair = x.map(xx => {
    const {m,p,t} = shape;
    const yt = 5*t*(.2969*Math.sqrt(xx)-.126*xx-.3516*xx*xx+.2843*xx**3-.1015*xx**4);
    const yc = xx < p ? m/(p*p)*(2*p*xx-xx*xx) : m/(1-p)**2*((1-2*p)+2*p*xx-xx*xx);
    const slope = xx < p ? 2*m/(p*p)*(p-xx) : 2*m/(1-p)**2*(p-xx);
    const theta = Math.atan(slope);
    return [[xx-yt*Math.sin(theta),yc+yt*Math.cos(theta)],[xx+yt*Math.sin(theta),yc-yt*Math.cos(theta)]];
  });
  return [...pair.map(p=>p[0]).reverse(),...pair.slice(1).map(p=>p[1])].map(([xx,yy])=>`${(48+xx*800).toFixed(1)},${(245-yy*880).toFixed(1)}`).join(' ');
}
