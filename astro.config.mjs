import { defineConfig } from 'astro/config';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  // 用户站点（friedmk.github.io）部署在根路径，无需 base
  // 以后绑定自己的域名时，改成你的域名即可，如 'https://friedmk.com'
  site: 'https://friedmk.github.io',
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  },
});
