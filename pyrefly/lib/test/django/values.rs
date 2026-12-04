/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::django_testcase;
use crate::test::django::util::django_env;
use crate::testcase;

django_testcase!(
    test_django_values_rows,
    r#"
from decimal import Decimal
from typing import TypedDict, assert_type
from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    price = models.DecimalField(max_digits=8, decimal_places=2)

BookRow = TypedDict("BookRow", {"author__name": str, "price": Decimal})

def rows() -> models.QuerySet[Book, BookRow]:
    return Book.objects.values("author__name", "price")

row = rows().get()
assert_type(row["author__name"], str)
assert_type(row["price"], Decimal)
projected = Book.objects.values("author__name", "price").filter(price__gt=0)
assert_type(projected.get()["author__name"], str)
assert_type(projected[0]["price"], Decimal)
for item in projected.iterator():
    assert_type(item["price"], Decimal)
assert_type(projected.create(price=1, author_id=1), Book)
projected.get()["price"] + "x"  # E: `+` is not supported between `Decimal` and `Literal['x']`
"#,
);

django_testcase!(
    test_django_values_list_rows,
    r#"
from decimal import Decimal
from typing import Any, assert_type
from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    price = models.DecimalField(max_digits=8, decimal_places=2)
    count = models.IntegerField()

assert_type(Book.objects.values_list("author__name", "price").first(), tuple[str, Decimal] | None)
assert_type(Book.objects.all().values_list("price", flat=True).first(), Decimal | None)
assert_type(Book.objects.values_list("price").get(), tuple[Decimal])
assert_type(Book.objects.values_list("id", flat=True).get(), int)
assert_type(Book.objects.values_list("pk", flat=True).get(), int)
assert_type(Book.objects.values_list("author", flat=True).get(), int)
assert_type(Book.objects.values_list("author_id", flat=True).get(), int)
named = Book.objects.values_list("author__name", "price", "count", named=True).get()
assert_type(named, Any)
"#,
);

django_testcase!(
    test_django_values_annotated_rows,
    r#"
from decimal import Decimal
from typing import Any, assert_type
from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    price = models.DecimalField(max_digits=8, decimal_places=2)

grouped = Book.objects.values("author__name").annotate(total=models.Sum("price"))
assert_type(grouped.get()["author__name"], str)
assert_type(grouped.get()["total"], Decimal | None)
total = models.Sum("price")
assert_type(Book.objects.values("author__name").annotate(total=total).get()["total"], Decimal | None)
assert_type(grouped.annotate(copied=models.F("total")).get()["copied"], Decimal | None)
assert_type(grouped.annotate(n=models.Count("pk")).get()["n"], int)
assert_type(grouped.values_list("total", flat=True).get(), Decimal | None)
assert_type(Book.objects.annotate(total=models.Sum("price")).values("total").get()["total"], Decimal | None)
assert_type(Book.objects.values(name=models.F("author__name")).get()["name"], str)
assert_type(Book.objects.values("price", n=models.Value(1)).get()["n"], int)
assert_type(Book.objects.values("price").annotate(total=models.Sum("price", output_field=models.IntegerField())).get()["total"], int | None)
assert_type(Book.objects.values("price").annotate(total=models.Sum("price", default=0)).get()["total"], Decimal)
assert_type(Book.objects.values("price").annotate(unknown=object()).get(), dict[str, Any])
"#,
);

django_testcase!(
    test_django_projection_annotation_fallbacks,
    r#"
from typing import Any, assert_type
from django.db import models

class Book(models.Model):
    title = models.CharField(max_length=100)

for title, n in Book.objects.values_list("title").annotate(n=models.Count("id")):
    assert_type(title, Any)
    assert_type(n, Any)
assert_type(Book.objects.values_list("title").annotate(n=models.Count("id")).get(), Any)
assert_type(Book.objects.values_list("title").annotate(models.Count("id")).get(), Any)
assert_type(Book.objects.values_list("title").annotate().get(), tuple[str])
assert_type(Book.objects.values_list("title", flat=True).annotate(n=models.Count("id")).get(), str)
assert_type(Book.objects.values("title", unknown=object()).get(), dict[str, Any])
assert_type(Book.objects.values("title").annotate(unknown=object()).get(), dict[str, Any])
assert_type(Book.objects.annotate(unknown=object()).values("unknown").get(), dict[str, Any])
assert_type(Book.objects.annotate(unknown=object()).values_list("unknown").get(), Any)

def dynamic(annotations: dict[str, Any]) -> None:
    assert_type(Book.objects.values_list("title").annotate(**annotations).get(), Any)
    assert_type(Book.objects.values("title").annotate(**annotations).get(), dict[str, Any])
"#,
);

django_testcase!(
    test_django_projection_reverse_keys,
    r#"
from typing import Any, assert_type
from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=10)

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE, related_name="books")
    title = models.CharField(max_length=10)

    @property
    def label(self) -> str:
        return self.title

class Review(models.Model):
    book = models.ForeignKey(Book, on_delete=models.CASCADE, related_name="reviews")

class DefaultBook(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    title = models.CharField(max_length=10)

assert_type(Book.objects.values_list("author", "title").get(), tuple[int, str])
assert_type(Author.objects.values_list("books", "name").get(), tuple[int | None, str])
assert_type(Author.objects.values_list("books", flat=True).get(), int | None)
assert_type(Author.objects.values("books").get()["books"], int | None)
assert_type(Review.objects.values_list("book__author__books", "id").get(), tuple[int | None, int])
assert_type(Author.objects.values_list("books__title", "name").get(), tuple[str | None, str])
assert_type(Author.objects.values_list("defaultbook__title", flat=True).get(), str | None)
assert_type(Author.objects.values("defaultbook__title").get()["defaultbook__title"], str | None)
assert_type(Author.objects.annotate(t=models.F("defaultbook__title")).get().t, str | None)
assert_type(Author.objects.annotate(k=models.F("books")).get().k, int | None)
assert_type(Book.objects.values("label").get(), dict[str, Any])
assert_type(Book.objects.annotate(t=models.F("label")).get().t, Any)
"#,
);

django_testcase!(
    test_django_values_allow_extra_keys,
    r#"
from typing import Any, assert_type
from django.db import models

class Book(models.Model):
    title = models.CharField(max_length=10)

row = Book.objects.values("title").get()
assert_type(row["title"], str)
row["extra"] = 1
row["object"] = object()
row.update({"another": 1})
assert_type(row["unresolved"], Any)
for annotated in Book.objects.values("title").annotate(n=models.Count("id")):
    assert_type(annotated["n"], int)
    annotated["extra"] = object()
"#,
);

testcase!(
    test_django_projection_unknown_preserves_declared_type,
    django_env().enable_partially_unknown_type_error(),
    r#"
from typing import Any, assert_type
from django.db import models

class Book(models.Model):
    title = models.CharField(max_length=10)

values = Book.objects.values("title", unresolved=object())
assert_type(values.get(), dict[str, Any])
annotated = Book.objects.values("title").annotate(unresolved=object())
assert_type(annotated.get(), dict[str, Any])
"#,
);

django_testcase!(
    test_django_values_fallbacks,
    r#"
from typing import Any, assert_type
from django.db import models

class Book(models.Model):
    title = models.CharField(max_length=100)

def dynamic(field: str, fields: list[str], flag: bool, expressions: dict[str, Any]) -> None:
    assert_type(Book.objects.values(field).get(), dict[str, Any])
    assert_type(Book.objects.values(*fields).get(), dict[str, Any])
    assert_type(Book.objects.values("title", **expressions).get(), dict[str, Any])
    assert_type(Book.objects.values_list(field).get(), Any)
    assert_type(Book.objects.values_list("title", flat=flag).get(), Any)
    assert_type(Book.objects.values_list("title", named=flag).get(), Any)

assert_type(Book.objects.values().get(), dict[str, Any])
assert_type(Book.objects.values("unresolved").get(), dict[str, Any])
assert_type(Book.objects.values_list().get(), Any)
assert_type(Book.objects.values_list("unresolved", flat=True).get(), Any)
assert_type(Book.objects.values_list("title", "title", named=True).get(), Any)
assert_type(Book.objects.values_list("title", flat=True, named=True).get(), Any)

class CustomQuerySet(models.QuerySet[Book]):
    def values_list(self, *fields: str | models.expressions.Combinable, flat: bool = False, named: bool = False) -> models.QuerySet[Book, Any]:
        return models.QuerySet[Book, Any]()

assert_type(CustomQuerySet().values_list("title", flat=True).get(), Any)
"#,
);
