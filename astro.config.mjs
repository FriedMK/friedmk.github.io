import { defineConfig } from 'astro/config';

export default defineConfig({
  // 情况一：绑定了自己的域名 → 直接填你的域名，不需要 base
  // 情况二：只用 GitHub Pages 默认地址（https://用户名.github.io/仓库名）→
  //   site 填 'https://用户名.github.io'，并把 base 改成 '/仓库名'
  site: 'https://friedmk.com',
  // base: '/blog',
});
