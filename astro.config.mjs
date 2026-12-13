import { defineConfig } from 'astro/config';

export default defineConfig({
  // 用户站点（fried-mk.github.io）部署在根路径，无需 base
  // 以后绑定自己的域名时，改成你的域名即可，如 'https://friedmk.com'
  site: 'https://fried-mk.github.io',
});
