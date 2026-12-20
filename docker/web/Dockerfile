# Dashboard: built once, served by nginx; the engine is reached through /api on the same address.
FROM node:20.18.1-alpine AS build
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
ENV VITE_ENGINE_URL=/api
RUN npm run build

FROM nginx:1.27.3-alpine
COPY docker/web/nginx.conf /etc/nginx/templates/default.conf.template
ENV ENGINE_URL=http://engine:8000
COPY --from=build /web/dist /usr/share/nginx/html
