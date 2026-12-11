/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::django_testcase;
use crate::test::django::util::django_env;
use crate::testcase;

// https://github.com/pyrefly-org/pyrefly/issues/5882
django_testcase!(
    test_prefetch_to_attr_basic,
    r#"
from typing import assert_type

from django.db import models
from django.db.models.query import QuerySet

class Author(models.Model):
    name = models.CharField(max_length=100)

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)

def f() -> None:
    authors = Author.objects.prefetch_related(
        models.Prefetch("book_set", queryset=Book.objects.all(), to_attr="books")
    )
    plain_queryset: QuerySet[Author, Author] = authors
    for author in authors:
        plain_author: Author = author
        assert_type(author.books, list[Book])
    Author().books  # E: Object of class `Author` has no attribute `books`
"#,
);

django_testcase!(
    test_prefetch_to_attr_without_queryset_and_many_to_many,
    r#"
from typing import assert_type

from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)

class Tag(models.Model):
    label = models.CharField(max_length=50)

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE, related_name="written_books")
    tags = models.ManyToManyField(Tag, related_name="tagged_books")

for author in Author.objects.prefetch_related(
    models.Prefetch("written_books", to_attr="books")
):
    assert_type(author.books, list[Book])

for book in Book.objects.prefetch_related(
    models.Prefetch("tags", to_attr="all_tags")
):
    assert_type(book.all_tags, list[Tag])

for tag in Tag.objects.prefetch_related(
    models.Prefetch("tagged_books", to_attr="all_books")
):
    assert_type(tag.all_books, list[Book])
"#,
);

django_testcase!(
    test_prefetch_to_attr_single_valued_relations,
    r#"
from typing import assert_type

from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)

class Profile(models.Model):
    author = models.OneToOneField(Author, on_delete=models.CASCADE)

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    editor = models.ForeignKey(Author, on_delete=models.CASCADE, null=True)

for book in Book.objects.prefetch_related(
    models.Prefetch("author", to_attr="prefetched_author"),
    models.Prefetch("editor", to_attr="prefetched_editor"),
    models.Prefetch(
        "author",
        queryset=Author.objects.annotate(book_count=models.Count("book")),
        to_attr="annotated_author",
    ),
    models.Prefetch(
        "editor",
        queryset=Author.objects.annotate(book_count=models.Count("book")),
        to_attr="annotated_editor",
    ),
):
    assert_type(book.prefetched_author, Author)
    assert_type(book.prefetched_editor, Author | None)
    assert_type(book.annotated_author.book_count, int)
    if book.annotated_editor is not None:
        assert_type(book.annotated_editor.book_count, int)

for author in Author.objects.prefetch_related(
    models.Prefetch("profile", to_attr="prefetched_profile")
):
    assert_type(author.prefetched_profile, Profile)
"#,
);

django_testcase!(
    test_prefetch_to_attr_chaining_and_annotate_interop,
    r#"
from typing import assert_type

from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    title = models.CharField(max_length=100)

class Review(models.Model):
    book = models.ForeignKey(Book, on_delete=models.CASCADE)
    score = models.IntegerField()

qs = (
    Author.objects.annotate(extra_name=models.F("name"))
    .prefetch_related(
        "book_set",
        models.Prefetch("book_set", queryset=Book.objects.filter(title="A"), to_attr="a_books"),
        models.Prefetch("book_set", Book.objects.filter(title="B"), "b_books"),
    )
    .filter(name="Alice")
    .only("name")
)

for author in qs:
    assert_type(author.extra_name, str)
    assert_type(author.a_books, list[Book])
    assert_type(author.b_books, list[Book])

first = qs.first()
if first is not None:
    assert_type(first.a_books, list[Book])

assert_type(qs.get().b_books, list[Book])
assert_type(qs[0].a_books, list[Book])
assert_type(next(qs.iterator()).a_books, list[Book])

reversed_order = Author.objects.prefetch_related(
    models.Prefetch("book_set", queryset=Book.objects.all(), to_attr="books")
).annotate(extra_name=models.F("name"))
for author in reversed_order:
    assert_type(author.books, list[Book])
    assert_type(author.extra_name, str)

nested_qs = Author.objects.prefetch_related(
    models.Prefetch(
        "book_set",
        queryset=Book.objects.annotate(score_total=models.Sum("review__score")).prefetch_related(
            models.Prefetch("review_set", queryset=Review.objects.all(), to_attr="reviews")
        ),
        to_attr="books",
    )
)
for author in nested_qs:
    for book in author.books:
        plain_book: Book = book
        assert_type(book.score_total, int | None)
        assert_type(book.reviews, list[Review])

async def check_async() -> None:
    async for author in qs:
        assert_type(author.a_books, list[Book])
"#,
);

django_testcase!(
    test_prefetch_to_attr_variables_annotations_and_custom_querysets,
    r#"
from typing import Literal, assert_type

from django.db import models
from django.db.models.query import QuerySet

class AuthorQuerySet(models.QuerySet["Author"]):
    def named(self) -> "AuthorQuerySet":
        return self.filter(name="Alice")

class BookQuerySet(models.QuerySet["Book"]):
    def titled(self) -> "BookQuerySet":
        return self.filter(title="T")

class Author(models.Model):
    name = models.CharField(max_length=100)
    objects = AuthorQuerySet.as_manager()

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    title = models.CharField(max_length=100)
    objects = BookQuerySet.as_manager()

class CustomPrefetch(models.Prefetch):
    pass

prefetch_var = models.Prefetch("book_set", queryset=Book.objects.titled(), to_attr="books")
for author in Author.objects.named().prefetch_related(prefetch_var):
    assert_type(author.books, list[Book])

def make_prefetch():
    return CustomPrefetch("book_set", queryset=Book.objects.all(), to_attr="custom_books")

for author in Author.objects.prefetch_related(make_prefetch()):
    assert_type(author.custom_books, list[Book])

def apply_typed(
    qs: QuerySet[Author],
    p: models.Prefetch[Literal["book_set"], QuerySet[Book], Literal["typed_books"]],
) -> None:
    for author in qs.prefetch_related(p):
        assert_type(author.typed_books, list[Book])

def apply_optional_qs(qs: QuerySet[Book] | None) -> None:
    for author in Author.objects.prefetch_related(
        models.Prefetch("book_set", queryset=qs, to_attr="maybe_filtered")
    ):
        assert_type(author.maybe_filtered, list[Book])

class Publisher(models.Model):
    name = models.CharField(max_length=100)

class StaffAuthor(models.Model):
    publisher = models.ForeignKey(Publisher, on_delete=models.CASCADE)
    objects = models.Manager.from_queryset(AuthorQuerySet)()

class StaffBook(models.Model):
    author = models.ForeignKey(StaffAuthor, on_delete=models.CASCADE)

def check_related_manager_and_from_queryset(pub: Publisher) -> None:
    for author in pub.staffauthor_set.prefetch_related(
        models.Prefetch("staffbook_set", queryset=StaffBook.objects.all(), to_attr="books")
    ):
        assert_type(author.books, list[StaffBook])

    for author in StaffAuthor.objects.prefetch_related(
        models.Prefetch("staffbook_set", queryset=StaffBook.objects.all(), to_attr="books")
    ):
        assert_type(author.books, list[StaffBook])
"#,
);

django_testcase!(
    test_prefetch_to_attr_edge_cases,
    r#"
from typing import assert_type

from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    title = models.CharField(max_length=100)

def pick_right[T](left: T, right: T) -> T:
    return right

# Nested lookup sets to_attr on the intermediate object, not on the root row.
for book in Book.objects.prefetch_related(
    models.Prefetch("author__book_set", queryset=Book.objects.all(), to_attr="other_books")
):
    book.other_books  # E: Object of class `Book` has no attribute `other_books`

# No to_attr or empty / dynamic to_attr does not add attributes.
def check_dynamic(name: str) -> None:
    for author in Author.objects.prefetch_related(
        models.Prefetch("book_set", queryset=Book.objects.all()),
        models.Prefetch("book_set", queryset=Book.objects.all(), to_attr=""),
        models.Prefetch("book_set", queryset=Book.objects.all(), to_attr=name),
    ):
        author.books  # E: Object of class `Author` has no attribute `books`

# prefetch_related(None) clears prefetches without failing.
for author in Author.objects.all().prefetch_related(None):
    assert_type(author.name, str)

# values() rows are dicts, not model instances.
for values_row in Author.objects.values("name").prefetch_related(
    models.Prefetch("book_set", queryset=Book.objects.all(), to_attr="books")
):
    values_row.books  # E: Object of class `dict` has no attribute `books`

# Prefetched attributes do not leak through generic calls mixed with plain rows.
prefetched = Author.objects.prefetch_related(
    models.Prefetch("book_set", queryset=Book.objects.all(), to_attr="books")
).get()
plain = Author.objects.get()
pick_right(prefetched, plain).books  # E: Object of class `Author` has no attribute `books`
pick_right(plain, prefetched).books  # E: Object of class `Author` has no attribute `books`
"#,
);

testcase!(
    test_prefetch_to_attr_cross_module_without_model_modules,
    {
        let mut env = django_env();
        env.add(
            "authors",
            r#"
from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)
"#,
        );
        env.add(
            "books",
            r#"
from django.db import models
from authors import Author

class Book(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
"#,
        );
        env
    },
    r#"
from typing import assert_type

from django.db import models
from authors import Author
from books import Book

for author in Author.objects.prefetch_related(
    models.Prefetch("book_set", queryset=Book.objects.all(), to_attr="books")
):
    assert_type(author.books, list[Book])
"#,
);
