FROM nginx:alpine

COPY docker/nginx/default.conf /etc/nginx/conf.d/default.conf

COPY docker/frontend/index.html /usr/share/nginx/html/index.html

EXPOSE 80
